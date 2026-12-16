'use strict';
const { describe, it, beforeEach, afterEach } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');

const compaction = require('../interface/server/compaction');
const reasoning = require('../interface/server/reasoning');
const datetime = require('../interface/server/datetime');
const llama = require('../interface/server/llama');
const ggufMeta = require('../interface/server/ggufMeta');
const inkling2 = require('../interface/server/inkling2');
const { DEFAULTS } = require('../interface/server/settings');
const twilParallel = require('../interface/server/twilParallel');
const { AgentBridge } = require('../interface/server/agentBridge');
const presence = require('../interface/server/presence');
const Markdown = require('../interface/public/markdown');
const { ThinkSplitter } = require('../interface/public/think-split');
const { ModelReadyGate } = require('../interface/public/model-ready');
const { spawn } = require('node:child_process');
const http = require('node:http');

describe('reasoning', () => {
  it('maps thinking levels and mutates payload cleanly', () => {
    assert.equal(reasoning.normalizeLevel('LOW'), 'low');
    assert.equal(reasoning.normalizeLevel('unknown'), 'medium');
    assert.equal(reasoning.budgetFor('low'), 512);
    assert.equal(reasoning.budgetFor('ultra'), -1);

    const p = { thinking_level: 'high', messages: [] };
    const budget = reasoning.applyThinkingParams(p, p.thinking_level);
    assert.equal(budget, 2048);
    assert.equal(p.thinking_level, undefined);
    assert.equal(p.reasoning_budget_tokens, 2048);
    assert.equal(p.reasoning_format, 'deepseek');
    assert.equal(p.chat_template_kwargs.enable_thinking, true);
  });
});

describe('datetime', () => {
  it('emits live Europe/London block', () => {
    const blk = datetime.buildDatetimeBlock(new Date('2026-06-15T12:30:00Z'));
    assert.match(blk, /<datetime>/);
    assert.match(blk, /Europe\/London/);
    assert.match(blk, /2026-06-15/);
    const singleDigitDay = datetime.formatNowLondon(new Date('2026-01-05T09:05:03Z'));
    assert.match(singleDigitDay.human, /^Monday 5 January 2026, 09:05:03 \(GMT, Europe\/London\)$/);
    assert.equal(singleDigitDay.isoLocal, '2026-01-05 09:05:03 Europe/London');
  });
});

describe('compaction', () => {
  it('clears older tool outputs and preserves recent ones', () => {
    const big = 'x'.repeat(2000);
    const msgs = [
      { role: 'system', content: 'sys' },
      { role: 'user', content: 'u1' },
      { role: 'assistant', content: '', reasoning_content: 'r'.repeat(800), tool_calls: [
        { id: 't1', function: { name: 'read_file', arguments: '{"path":"a.js"}' } },
        { id: 't2', function: { name: 'read_file', arguments: '{"path":"b.js"}' } },
        { id: 't3', function: { name: 'read_file', arguments: '{"path":"c.js"}' } },
      ] },
      { role: 'tool', tool_call_id: 't1', content: big },
      { role: 'tool', tool_call_id: 't2', content: big },
      { role: 'tool', tool_call_id: 't3', content: big },
    ];
    const res = compaction.clearOlderToolResults(msgs, { contextSize: 4096, hasTools: true });
    assert.equal(res.clearedCount, 1);
    assert.match(res.messages[3].content, /cleared read_file/);
    assert.equal(res.messages[4].content, big);
    assert.equal(res.messages[5].content, big);
    assert.equal(res.messages[2].reasoning_content, undefined);
  });

  it('compacts multi-turn history into summary + retained recent turns', async () => {
    const msgs = [{ role: 'system', content: 'sys' }];
    for (let i = 0; i < 6; i++) {
      msgs.push({ role: 'user', content: `request ${i} ` + 'a'.repeat(400) });
      msgs.push({ role: 'assistant', content: `answer ${i} ` + 'b'.repeat(400) });
    }
    const res = await compaction.compactHistory(msgs, { contextSize: 4096, hasTools: false });
    assert.equal(res.compacted, true);
    assert.equal(res.messages[0].role, 'system');
    assert.match(res.messages[1].content, /\[Compacted Session Summary/);
    assert.equal(res.messages.at(-1).content.startsWith('answer 5'), true);
  });

  it('compactHistoryStable preserves KV prefix for short multi-turn chats and pins summary checkpoints', async () => {
    compaction.resetStableCheckpoints();
    // 8 short turns stay well under token trigger: must NOT compact or rewrite messages[0]
    const shortMsgs = [];
    for (let i = 0; i < 8; i++) {
      shortMsgs.push({ role: 'user', content: `hi ${i}` });
      shortMsgs.push({ role: 'assistant', content: `ok ${i}` });
    }
    const shortRes = await compaction.compactHistoryStable(shortMsgs, { contextSize: 8192, hasTools: false });
    assert.equal(shortRes.compacted, false);
    assert.equal(shortRes.messages.length, shortMsgs.length);
    assert.deepEqual(shortRes.messages, shortMsgs);

    // Once token pressure exceeds trigger, compact once and reuse the exact summary prefix on the next turn
    const longMsgs = [];
    for (let i = 0; i < 6; i++) {
      longMsgs.push({ role: 'user', content: `request ${i} ` + 'a'.repeat(900) });
      longMsgs.push({ role: 'assistant', content: `answer ${i} ` + 'b'.repeat(900) });
    }
    const r1 = await compaction.compactHistoryStable(longMsgs, { contextSize: 4096, hasTools: false });
    assert.equal(r1.compacted, true);
    assert.match(r1.messages[0].content, /\[Compacted Session Summary/);

    const nextTurnMsgs = [...longMsgs, { role: 'user', content: 'short follow-up' }];
    const r2 = await compaction.compactHistoryStable(nextTurnMsgs, { contextSize: 4096, hasTools: false });
    assert.equal(r2.compacted, false);
    assert.equal(r2.reusedCheckpoint, true);
    // Prefix up through the previous turn's messages must remain byte-identical for KV-cache reuse
    assert.deepEqual(r2.messages.slice(0, r1.messages.length), r1.messages);
    assert.equal(r2.messages.at(-1).content, 'short follow-up');
  });
});

describe('chats persistence & search', () => {
  let tmpDir;
  let chats;

  beforeEach(() => {
    tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'localai-chats-'));
    process.env.DATA_DIR = tmpDir;
    delete require.cache[require.resolve('../interface/server/paths')];
    delete require.cache[require.resolve('../interface/server/chats')];
    chats = require('../interface/server/chats');
    chats.resetIndex();
  });

  afterEach(() => {
    delete process.env.DATA_DIR;
    fs.rmSync(tmpDir, { recursive: true, force: true });
  });

  it('counts only eligible recents toward the limit and keeps all pins', () => {
    const pinned = chats.create('Pinned');
    chats.setPinned(pinned.id, true);
    for (const [id, updatedAt] of [['old', 1], ['recent', 2]]) {
      chats.save({ id, title: id, updatedAt, messages: [{ content: id }] });
    }
    chats.create('Empty');
    const opts = { limit: 1, includeEmpty: false };
    const all = chats.list({ includeEmpty: false });
    assert.equal(all.length, 3);
    const page = chats.list(opts);
    assert.equal(page[0].id, pinned.id);
    assert.deepEqual(page, all.slice(0, 2));
    page.pop();
    assert.deepEqual(chats.list(opts), all.slice(0, 2));
    chats.remove(all[1].id);
    assert.deepEqual(chats.list(opts).map(c => c.id), [pinned.id, all[2].id]);
  });

  it('shortens long automatic chat titles with a single ellipsis', () => {
    const chat = chats.create('New chat');
    const saved = chats.upsertMessage(chat.id, { id: 'm1', role: 'user', content: 'a'.repeat(49) });
    assert.equal(saved.title, 'a'.repeat(48) + '\u2026');
  });

  it('creates, upserts, pins, lists, searches, and deletes chats', () => {
    const c1 = chats.create('Alpha chat');
    const c2 = chats.create('New chat');
    chats.upsertMessage(c2.id, { id: 'm1', role: 'user', content: 'Find the quantum flux capacitor' });
    chats.setPinned(c1.id, true);

    const listed = chats.list({ limit: 10 });
    assert.equal(listed.length, 2);
    assert.equal(listed[0].id, c1.id);
    assert.match(listed[1].title, /quantum flux/);

    const titleHits = chats.search('alpha');
    assert.equal(titleHits.length, 1);
    assert.equal(titleHits[0].id, c1.id);

    const bodyHits = chats.search('capacitor');
    assert.equal(bodyHits.length, 1);
    assert.equal(bodyHits[0].id, c2.id);

    // External modification on disk invalidates get() cache via (mtimeMs, size)
    const c2Path = path.join(tmpDir, 'chats', `${c2.id}.json`);
    const ext = JSON.parse(fs.readFileSync(c2Path, 'utf8'));
    ext.title = 'Externally edited chat';
    fs.writeFileSync(c2Path, JSON.stringify(ext), 'utf8');
    const future = new Date(Date.now() + 5000);
    fs.utimesSync(c2Path, future, future);
    assert.equal(chats.get(c2.id).title, 'Externally edited chat');

    chats.removeMany([c1.id, c2.id]);
    assert.equal(chats.list().length, 0);
  });
});

describe('AgentBridge', () => {
  it('identifies risky tools', () => {
    const b = new AgentBridge();
    assert.equal(b.isRisky('write_file'), true);
    assert.equal(b.isRisky('edit_file'), true);
    assert.equal(b.isRisky('run_command'), true);
    assert.equal(b.isRisky('read_file'), false);
  });

  it('resolves runTurn immediately on done event without polling delay', async () => {
    const b = new AgentBridge();
    const writes = [];
    b.status.running = true;
    b.proc = {
      stdin: { writable: true, write: (chunk) => writes.push(JSON.parse(chunk)) },
    };
    const t0 = Date.now();
    const p = b.runTurn({ text: 'hello' });
    assert.equal(writes.length, 1);
    const turnId = writes[0].id;
    b._emit({ type: 'done', turn_id: turnId, content: 'hi' });
    const res = await p;
    assert.equal(res.content, 'hi');
    assert.ok(Date.now() - t0 < 30, 'event-driven runTurn should settle without 50ms poll delay');
  });
});

describe('llama launch environment & args', () => {
  it('routes only balanced TwIL to full CUDA without draft pairing or KV changes', async () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'twil-'));
    const name = 'TwIL-8B-Q4_K_M-balanced.gguf';
    const model = path.join(dir, name);
    try {
      fs.writeFileSync(model, Buffer.alloc(2 * 1024 * 1024));
      fs.writeFileSync(path.join(dir, 'mtp-' + name), '');
      fs.writeFileSync(path.join(dir, 'mmproj-other.gguf'), '');
      const [entry] = require('../interface/server/models').scan(dir);
      assert.equal(entry.isTwil, true);
      assert.equal(entry.mmproj, null);
      const settings = { ...DEFAULTS, gpu_layers: 0, parallel_slots: 4, flash_attn: false,
        extra_args: ['--spec-type', 'ngram-mod', '-md', 'draft.gguf', '--device=none',
          '-ot', '.*=CPU', '-ctk', 'f16', '--cache-type-v=f16'] };
      const args = llama.buildArgs(settings, entry.path, null);
      for (const [flag, value] of Object.entries({
        '-ngl': 'all', '-dev': 'CUDA0', '-fit': 'off', '-np': '32', '-ub': '64', '-fa': 'on', '-ctk': 'f16', '--cache-type-v': 'f16',
      })) {
        assert.ok(args.includes(flag));
        assert.equal(args[args.indexOf(flag) + 1], value);
      }
      assert.ok(args.includes('-kvu'));
      assert.equal(args[args.indexOf('-c') + 1], '8192');
      // Default batched TwIL (no explicit KV flags) selects lossless Q8_0 KV + 12288 unified KV floor.
      const defaultTwilArgs = llama.buildArgs({ ...DEFAULTS, context_size: 8192 }, entry.path, null);
      assert.equal(defaultTwilArgs[defaultTwilArgs.indexOf('-c') + 1], '12288');
      assert.equal(defaultTwilArgs[defaultTwilArgs.indexOf('-ctk') + 1], 'q8_0');
      assert.equal(defaultTwilArgs[defaultTwilArgs.indexOf('-ctv') + 1], 'q8_0');
      const singleArgs = llama.buildArgs({ ...settings, twil_batch_decode: false }, entry.path, null);
      assert.equal(singleArgs[singleArgs.indexOf('-np') + 1], '1');
      assert.equal(singleArgs[singleArgs.indexOf('-ub') + 1], '512');
      assert.equal(singleArgs.includes('-kvu'), false);
      assert.doesNotMatch(args.join(' '), /spec-|draft|mtp-|=none|=CPU/);
      assert.equal(await llama.adoptIfMatching(settings, model), null);
      const other = llama.buildArgs(DEFAULTS, model.replace('-balanced', ''), null);
      assert.equal(other[other.indexOf('-ngl') + 1], 'auto');
    } finally {
      fs.rmSync(dir, { recursive: true });
    }
  });

  it('isolates TwIL graph replay and refuses unverified, partial or spilling offload', () => {
    const base = { GGML_CUDA_DISABLE_GRAPHS: '1',
      GGML_CUDA_TWIL_PREFILL: '0', GGML_CUDA_TWIL_BATCH_DECODE: '0', GGML_CUDA_TWIL_SHORTLIST: '128', GGML_CUDA_TWIL_PCIE_PCT: '9',
      LLAMA_ARG_SPEC_TYPE: 'draft-mtp' };
    const env = llama.buildChildEnv(base, 'bin', { isTwil: true, cudaDirs: [] });
    assert.equal(env.GGML_CUDA_ALLOW_PASCAL_GRAPHS, '1');
    assert.equal(env.GGML_CUDA_TWIL_MMVQ, '9');
    assert.equal(env.GGML_CUDA_TWIL_PREFILL, '1');
    assert.equal(env.GGML_CUDA_TWIL_BATCH_DECODE, '1');
    assert.equal(env.GGML_CUDA_TWIL_AMBR, '1');
    const noAmbrEnv = llama.buildChildEnv(base, 'bin', { isTwil: true, twilAmbr: 0, cudaDirs: [] });
    assert.equal(noAmbrEnv.GGML_CUDA_TWIL_AMBR, undefined);
    const singleEnv = llama.buildChildEnv(base, 'bin', { isTwil: true, twilBatchDecode: false, cudaDirs: [] });
    assert.equal(singleEnv.GGML_CUDA_TWIL_BATCH_DECODE, undefined);
    assert.equal(llama.buildChildEnv(base, 'bin', { cudaDirs: [] }).GGML_CUDA_TWIL_MMVQ, undefined);
    assert.equal(DEFAULTS.twil_parallel_single_stream, false);
    assert.equal(DEFAULTS.twil_ambr, 1);
    for (const key of Object.keys(base)) {
      if (key !== 'GGML_CUDA_TWIL_PREFILL' && key !== 'GGML_CUDA_TWIL_BATCH_DECODE') assert.equal(env[key], undefined);
    }
    const twil = require('../interface/server/twil');
    const rt = llama.createRuntimeState({ freeMib: 7500 });
    assert.match(twil.offloadError(rt), /full CUDA0/);
    llama.updateRuntimeFromLogLine(rt, 'CUDA0 model buffer size = 4800 MiB');
    llama.updateRuntimeFromLogLine(rt, 'offloaded 32/33 layers to GPU');
    assert.match(twil.offloadError(rt), /full CUDA0/);
    llama.updateRuntimeFromLogLine(rt, 'offloaded 33/33 layers to GPU');
    assert.equal(twil.offloadError(rt), null);
    llama.updateRuntimeFromLogLine(rt, 'CUDA0 KV buffer size = 3000 MiB');
    assert.match(twil.offloadError(rt), /VRAM/);
  });

  it('distinguishes a selected TwIL mode from the kernel actually dispatched', () => {
    const env = llama.buildChildEnv({}, 'bin', { isTwil: true, twilMmvq: 2, cudaDirs: [] });
    assert.equal(env.GGML_CUDA_TWIL_MMVQ, '2');
    const rt = llama.createRuntimeState();
    llama.updateRuntimeFromLogLine(rt, 'TwIL: paired MMVQ active (sm_61, q4_K, mode=2, packed=1)');
    llama.updateRuntimeFromLogLine(rt, 'TwIL: paired MMVQ active (sm_61, q6_K, mode=2, packed=0)');
    llama.updateRuntimeFromLogLine(rt, 'TwIL: DP4A prefill active (sm_61, q4_K, fused_glu=1, regs=96, local=0B, smem=15872B)');
    assert.equal(rt.twilKernelMode, 2);
    assert.equal(rt.twilPacked, true);
    assert.equal(rt.twilPrefillActive, true);
    assert.equal(rt.twilPrefillFusedGlu, true);
    assert.equal(rt.twilPrefillRegs, 96);
    assert.equal(rt.twilPrefillLocalBytes, 0);
    assert.throws(() => llama.buildChildEnv({}, 'bin', { isTwil: true, twilMmvq: 11 }), /Invalid TwIL/);
  });

  it('reports warp-local reductions, vector reads, and v2 streaming/shortlist markers only when dispatched', () => {
    for (const [mode, warp, vector] of [[4, 1, 0], [5, 1, 1], [6, 0, 1]]) {
      const env = llama.buildChildEnv({}, 'bin', { isTwil: true, twilMmvq: mode, cudaDirs: [] });
      const rt = llama.createRuntimeState();
      llama.updateRuntimeFromLogLine(rt, `TwIL: paired MMVQ active (sm_61, q4_K, mode=${env.GGML_CUDA_TWIL_MMVQ}, packed=1) warp_row=${warp} vector_load=${vector}`);
      assert.equal(rt.twilKernelMode, mode);
      assert.equal(Boolean(rt.twilWarpRow), Boolean(warp));
      assert.equal(Boolean(rt.twilVectorLoad), Boolean(vector));
      assert.equal(Boolean(rt.twilV2), false);
    }
    const env10 = llama.buildChildEnv({}, 'bin', { isTwil: true, twilMmvq: 10, cudaDirs: [] });
    assert.equal(env10.GGML_CUDA_TWIL_MMVQ, '10');
    const rt10 = llama.createRuntimeState();
    llama.updateRuntimeFromLogLine(rt10, 'TwIL: paired MMVQ active (sm_61, q6_K, mode=10, packed=1) warp_row=1 vector_load=1 twil_v2=1 rpw=2 pcie_pct=4');
    llama.updateRuntimeFromLogLine(rt10, 'TwIL: v2 fused GLU active (sm_61, q4_K, mode=10, q8_scratch=1, pcie_pct=4)');
    llama.updateRuntimeFromLogLine(rt10, 'TwIL: v2 fused QKV active (sm_61, Q=q4_K, K=q4_K, V=q6_K, rows=4096+1024+1024)');
    llama.updateRuntimeFromLogLine(rt10, 'TwIL: SVD-INT8 Q6_K LM-head shortlist active (sm_61, V=100352, K=4096, D=128, shortlist=4096)');
    assert.equal(rt10.twilKernelMode, 10);
    assert.equal(rt10.twilV2, true);
    assert.equal(rt10.twilFusedGlu, true);
    assert.equal(rt10.twilGluQ8Scratch, true);
    assert.equal(rt10.twilFusedQkv, true);
    assert.equal(rt10.twilShortlistK, 4096);
    assert.equal(rt10.twilPciePct, 4);

    const rtBatch = llama.createRuntimeState();
    llama.updateRuntimeFromLogLine(rtBatch, 'TwIL: SoA32 in-place repack active (sm_61, zero-VRAM-overhead, 64B-aligned Q4_K/Q6_K)');
    llama.updateRuntimeFromLogLine(rtBatch, 'TwIL: DP4A batched decode active (sm_61, q4_K, J=32, fused_glu=1, soa32=1, split_k=2, regs=92, local=0B, smem=10752B)');
    llama.updateRuntimeFromLogLine(rtBatch, 'TwIL: DP4A prefill active (sm_61, q6_K, fused_glu=0, regs=120, local=0B, smem=29696B, soa32=1)');
    assert.equal(rtBatch.twilBatchDecodeActive, true);
    assert.equal(rtBatch.twilBatchJ, 32);
    assert.equal(rtBatch.twilBatchFusedGlu, true);
    assert.equal(rtBatch.twilSoa32, true);
    assert.equal(rtBatch.twilBatchSplitK, 2);
    assert.equal(rtBatch.twilBatchRegs, 92);
    assert.equal(rtBatch.twilBatchLocalBytes, 0);
    assert.equal(rtBatch.twilBatchSmemBytes, 10752);
    assert.equal(rtBatch.twilPrefillActive, true);
    assert.equal(rtBatch.twilPrefillRegs, 120);
  });

  it('preserves Windows Path case-insensitively without creating duplicate PATH keys', () => {
    const baseEnv = {
      Path: 'C:\\Windows\\System32;C:\\Custom\\CUDA\\bin',
    };
    const childEnv = llama.buildChildEnv(baseEnv, 'D:\\LocalAI\\llama.cpp\\build-cuda\\bin', {
      platform: 'win32',
      cudaDirs: ['C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.8\\bin'],
    });
    assert.equal('PATH' in childEnv, false);
    assert.equal(
      childEnv.Path,
      'D:\\LocalAI\\llama.cpp\\build-cuda\\bin;C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.8\\bin;C:\\Windows\\System32;C:\\Custom\\CUDA\\bin'
    );
  });

  it('uses auto-fit for generic models and skips --cache-reuse for multimodal models', () => {
    const genericArgs = llama.buildArgs(
      { ...DEFAULTS, gpu_layers: 'auto', context_size: 8192 },
      '/models/Generic-Model-Q4_K_M.gguf',
      null
    );
    assert.equal(genericArgs[genericArgs.indexOf('-ngl') + 1], 'auto');
    assert.equal(genericArgs[genericArgs.indexOf('-fit') + 1], 'on');
    assert.equal(genericArgs[genericArgs.indexOf('-fitc') + 1], '8192');
    assert.equal(genericArgs[genericArgs.indexOf('-fa') + 1], 'on');
    assert.equal(genericArgs[genericArgs.indexOf('--checkpoint-min-step') + 1], '512');
    assert.equal(genericArgs[genericArgs.indexOf('--cache-reuse') + 1], '256');

    // Multimodal models skip --cache-reuse; explicit user overrides are honored
    const mmArgs = llama.buildArgs(
      { ...DEFAULTS, extra_args: ['--jinja', '--checkpoint-min-step', '1024'] },
      '/models/Qwen3-VL.gguf',
      '/models/mmproj-Qwen3-VL.gguf'
    );
    assert.equal(mmArgs.includes('--cache-reuse'), false);
    assert.equal(mmArgs[mmArgs.indexOf('--checkpoint-min-step') + 1], '1024');
    assert.equal(mmArgs.filter((a) => a === '--checkpoint-min-step').length, 1);
  });

  it('reads GGUF tensor layout and array-valued head_count while skipping tokenizer arrays', () => {
    const packStr = (s) => {
      const b = Buffer.from(s, 'utf8');
      const len = Buffer.alloc(8);
      len.writeBigUInt64LE(BigInt(b.length), 0);
      return Buffer.concat([len, b]);
    };
    const u32 = (v) => { const b = Buffer.alloc(4); b.writeUInt32LE(v, 0); return b; };
    const u64 = (v) => { const b = Buffer.alloc(8); b.writeBigUInt64LE(BigInt(v), 0); return b; };

    const chunks = [
      Buffer.from('GGUF', 'utf8'),
      u32(3), u64(3), u64(3), // version=3, 3 tensors, 3 KVs
      // KV 1: general.architecture = granite
      packStr('general.architecture'), u32(8), packStr('granite'),
      // KV 2: granite.attention.head_count = [24, 24]
      packStr('granite.attention.head_count'), u32(9), u32(4), u64(2), u32(24), u32(24),
      // KV 3: tokenizer.ggml.tokens = ["a", "b"] (skipped)
      packStr('tokenizer.ggml.tokens'), u32(9), u32(8), u64(2), packStr('a'), packStr('b'),
      // Tensor 1: token_embd.weight [2304, 1024] Q8_0 (8)
      packStr('token_embd.weight'), u32(2), u64(2304), u64(1024), u32(8), u64(0),
      // Tensor 2: blk.0.attn_q.weight [2304, 2304] Q4_K (12)
      packStr('blk.0.attn_q.weight'), u32(2), u64(2304), u64(2304), u32(12), u64(0),
      // Tensor 3: output.weight [2304, 1024] Q8_0 (8)
      packStr('output.weight'), u32(2), u64(2304), u64(1024), u32(8), u64(0),
    ];

    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'localai-gguf-'));
    try {
      const f = path.join(tmp, 'dense.gguf');
      fs.writeFileSync(f, Buffer.concat(chunks));
      const meta = ggufMeta.readGgufMeta(f, 1024 * 1024, { includeTensorLayout: true });
      assert.equal(meta.architecture, 'granite');
      assert.equal(meta.headCount, 24);
      assert.ok(meta.tensorLayout);
      assert.ok(meta.tensorLayout.denseWeightBytes > 0);
      assert.ok(meta.tensorLayout.nonMoeGpuMib > 2);
      assert.ok(meta.tensorLayout.cpuBaseMib > 2);
      assert.equal(meta.hasEmbeddedMtp, false);
      assert.equal(ggufMeta.hasEmbeddedMtp(f), false);
    } finally {
      fs.rmSync(tmp, { recursive: true, force: true });
    }
  });

  it('detects silent CPU fallback and WDDM VRAM overflow from llama-server logs', () => {
    const okRt = llama.createRuntimeState({ freeMib: 7600, totalMib: 8192, name: 'GTX 1080' });
    for (const line of [
      'ggml_cuda_init: found 1 CUDA devices:',
      '  Device 0: NVIDIA GeForce GTX 1080, compute capability 6.1, VMM: yes',
      'load_tensors: offloaded 25/25 layers to GPU',
      'load_tensors:        CUDA0 model buffer size =  6200.00 MiB',
      'load_tensors:          CPU model buffer size =  7800.00 MiB',
      'llama_kv_cache:      CUDA0 KV buffer size =   360.00 MiB',
      'llama_context:      CUDA0 compute buffer size =   420.00 MiB',
    ]) {
      llama.updateRuntimeFromLogLine(okRt, line);
    }
    const okHealth = llama.evaluateRuntimeHealth(okRt);
    assert.equal(okHealth.cpuFallback, false);
    assert.equal(okHealth.vramOverflowMib, 0);
    assert.equal(okHealth.warning, null);

    const spillRt = llama.createRuntimeState({ freeMib: 6800, totalMib: 8192, name: 'GTX 1080' });
    for (const line of [
      'load_tensors: offloaded 25/25 layers to GPU',
      'load_tensors:        CUDA0 model buffer size =  6600.00 MiB',
      'load_tensors:          CPU model buffer size =  7800.00 MiB',
      'llama_kv_cache:      CUDA0 KV buffer size =   450.00 MiB',
      'llama_context:      CUDA0 compute buffer size =   450.00 MiB',
    ]) {
      llama.updateRuntimeFromLogLine(spillRt, line);
    }
    const spillHealth = llama.evaluateRuntimeHealth(spillRt);
    assert.equal(spillHealth.cpuFallback, false);
    assert.ok(spillHealth.vramOverflowMib > 0);
    assert.match(spillHealth.warning, /VRAM overflow/i);

    const cpuRt = llama.createRuntimeState({ freeMib: 7600, totalMib: 8192, name: 'GTX 1080' });
    llama.updateRuntimeFromLogLine(cpuRt, 'load_tensors: offloaded 0/25 layers to GPU');
    llama.updateRuntimeFromLogLine(cpuRt, 'load_tensors: CPU model buffer size = 14000.00 MiB');
    const cpuHealth = llama.evaluateRuntimeHealth(cpuRt);
    assert.equal(cpuHealth.cpuFallback, true);
    assert.match(cpuHealth.warning, /0 layers on CUDA/i);
  });

  it('parses llama-server port flags without false-matching -np and parses POSIX ps output', () => {
    assert.equal(llama.parsePortFromCmd('llama-server -m foo.gguf --port 8081 -np 1'), 8081);
    assert.equal(llama.parsePortFromCmd('llama-server -m foo.gguf --port=8082 -np 1'), 8082);
    assert.equal(llama.parsePortFromCmd('llama-server -m foo.gguf -p 8083 -np 1'), 8083);
    assert.equal(llama.parsePortFromCmd('llama-server -m foo.gguf -p=8084 -np 1'), 8084);
    assert.equal(llama.parsePortFromCmd('llama-server -m foo.gguf -np 1 --jinja'), null);

    const psOut = [
      '  101 /Users/a b/Personal Development/LocalAI/llama.cpp/bin/llama-server -m foo.gguf --port 8081',
      '  102 llama-server --port=8082',
      '  103 grep llama-server',
      '  104 node /tmp/llama-server.js --port 8081',
      `  ${process.pid} llama-server --port 8081`,
    ].join('\n');
    const parsed = llama.parsePosixPsOutput(psOut);
    assert.equal(parsed.length, 2);
    assert.equal(parsed[0].ProcessId, 101);
    assert.equal(parsed[0].ExecutablePath, '/Users/a b/Personal Development/LocalAI/llama.cpp/bin/llama-server');
    assert.equal(parsed[1].ProcessId, 102);
  });

  it('stopServedPort stops adopted server via listening port and cancels in-flight selectModel', async () => {
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'localai-unload-'));
    const serverScript = path.join(tmp, 'fake-llama.js');
    fs.writeFileSync(serverScript, `
      const http = require('http');
      const port = Number(process.argv[2]);
      const srv = http.createServer((req, res) => {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        if (req.url === '/health') return res.end(JSON.stringify({ status: 'ok' }));
        if (req.url === '/props') return res.end(JSON.stringify({ model_path: '/tmp/m.gguf' }));
        res.end('{}');
      });
      srv.listen(port, '127.0.0.1', () => process.stdout.write('READY\\n'));
    `, 'utf8');

    const getFreePort = () => new Promise((resolve, reject) => {
      const s = http.createServer();
      s.listen(0, '127.0.0.1', () => {
        const p = s.address().port;
        s.close(() => resolve(p));
      });
      s.on('error', reject);
    });

    const servedPort = await getFreePort();
    const unrelatedPort = await getFreePort();
    const spawnFake = (port) => new Promise((resolve, reject) => {
      const child = spawn(process.execPath, [serverScript, String(port)], { stdio: ['ignore', 'pipe', 'pipe'] });
      child.once('error', reject);
      child.stdout.on('data', (d) => {
        if (String(d).includes('READY')) resolve(child);
      });
    });

    const adoptedProc = await spawnFake(servedPort);
    const unrelatedProc = await spawnFake(unrelatedPort);
    const prevState = { ...llama.state };
    try {
      // Simulate an adopted server whose PID was NOT stored in state.child or state.adoptedPid.
      llama.state.child = null;
      llama.state.adopted = true;
      llama.state.adoptedPid = null;
      llama.state.port = servedPort;
      llama.state.phase = 'ready';
      const genBefore = llama.state.loadGen;

      const res = await llama.stopServedPort(servedPort);
      assert.ok(llama.state.loadGen > genBefore, 'stopServedPort should bump loadGen to cancel in-flight loads');
      assert.ok(res.killed.includes(adoptedProc.pid), `expected ${adoptedProc.pid} in ${JSON.stringify(res.killed)}`);
      assert.equal((await llama.probe(servedPort)).ok, false);
      assert.equal((await llama.probe(unrelatedPort)).ok, true, 'must not kill unrelated server on another port');
    } finally {
      try { adoptedProc.kill('SIGKILL'); } catch { /* */ }
      try { unrelatedProc.kill('SIGKILL'); } catch { /* */ }
      Object.assign(llama.state, prevState);
      fs.rmSync(tmp, { recursive: true, force: true });
    }
  });
});

describe('presence tab-close unload', () => {
  afterEach(() => {
    presence.reset();
  });

  const wait = (ms) => new Promise((r) => setTimeout(r, ms));

  it('honors unload_grace_ms=0 and only unloads after the last tab closes', async () => {
    const unloaded = [];
    presence.configure({
      getSettings: () => ({ unload_on_tab_close: true, unload_grace_ms: 0, llama_port: 8081 }),
      unloadServer: async (port) => { unloaded.push(port); return { port }; },
    });
    assert.equal(presence.snapshot().graceMs, 0);

    presence.connect('tab-1', { end() {} });
    presence.connect('tab-2', { end() {} });
    presence.disconnect('tab-1', 'sse-close');
    await wait(30);
    assert.deepEqual(unloaded, [], 'must not unload while second tab is open');

    presence.disconnect('tab-2', 'sse-close');
    await wait(30);
    assert.deepEqual(unloaded, [8081]);
  });

  it('handles beacon-leave before SSE connect and prevents late SSE/cancel-unload from blocking unload', async () => {
    const unloaded = [];
    presence.configure({
      getSettings: () => ({ unload_on_tab_close: true, unload_grace_ms: 40, llama_port: 8081 }),
      unloadServer: async (port) => { unloaded.push(port); return { port }; },
    });

    // Tab closes before its SSE stream even registers.
    presence.disconnect('fast-tab', 'beacon-leave');
    assert.equal(presence.snapshot().unloadScheduled, true);
    // Late SSE stream and late cancel-unload from the already-closed tab are rejected/ignored.
    assert.equal(presence.connect('fast-tab', { end() {} }), null);
    presence.cancelUnload('api', { id: 'fast-tab' });
    assert.equal(presence.clientCount(), 0);

    await wait(80);
    assert.deepEqual(unloaded, [8081]);
  });

  it('extends rather than permanently disarming unload on cancel-unload at zero clients, and ignores stale res close', async () => {
    const unloaded = [];
    presence.configure({
      getSettings: () => ({ unload_on_tab_close: true, unload_grace_ms: 40, llama_port: 8081 }),
      unloadServer: async (port) => { unloaded.push(port); return { port }; },
    });

    const res1 = { end() {} };
    const res2 = { end() {} };
    presence.connect('same-id', res1);
    presence.connect('same-id', res2);
    // Stale close from res1 must NOT disconnect active res2.
    presence.disconnect('same-id', 'sse-close', res1);
    assert.equal(presence.clientCount(), 1);

    // Active res2 disconnects -> schedules unload.
    presence.disconnect('same-id', 'sse-close', res2);
    assert.equal(presence.snapshot().unloadScheduled, true);

    // A booting tab calls cancel-unload but closes before SSE connects -> unload still fires.
    presence.cancelUnload('api', { id: 'booting-tab' });
    assert.equal(presence.snapshot().unloadScheduled, true);
    await wait(80);
    assert.deepEqual(unloaded, [8081]);
  });
});

describe('streaming markdown & think-split equivalence', () => {
  it('incremental streaming Markdown.render matches single-shot full render byte-for-byte', () => {
    const makeNode = () => ({
      className: '',
      children: [],
      innerHTML: '',
      textContent: '',
      appendChild(n) { this.children.push(n); return n; },
      replaceChildren() { this.children.length = 0; },
    });
    const prevDoc = global.document;
    global.document = { createElement: () => makeNode() };
    try {
      const sample = [
        '# Title',
        '',
        'Intro **bold** and `code` with [link](https://example.com) and $\\alpha^2$.',
        '',
        '- item 1',
        '- item 2',
        '',
        '- item 3 after blank line',
        '',
        '```js',
        'const x = 42;',
        'return x * 2;',
        '```',
        '',
        '| A | B |',
        '|---|---|',
        '| 1 | `two` |',
        '| 3 | *four* |',
        '',
        '> quote line 1',
        '>',
        '> quote line 2',
        '',
        'Setext Heading',
        '==============',
        '',
        'Final paragraph.',
      ].join('\n');

      const streamed = makeNode();
      for (let i = 1; i <= sample.length; i += 7) {
        Markdown.render(streamed, sample.slice(0, i));
      }
      Markdown.render(streamed, sample);

      const single = makeNode();
      Markdown.render(single, sample);

      assert.deepEqual(
        streamed.children.map((c) => c.innerHTML),
        single.children.map((c) => c.innerHTML)
      );
    } finally {
      global.document = prevDoc;
    }
  });

  it('ThinkSplitter produces identical output for 1-char and multi-char streaming including split tags and sticky heal', () => {
    const src = '<think>plan step 1</think>answer with a < b and <|channel>thought more thought<channel|>done';
    const run = (step) => {
      const sp = new ThinkSplitter();
      for (let i = 0; i < src.length; i += step) sp.pushContent(src.slice(i, i + step));
      sp.flush();
      return sp.totals();
    };
    const by1 = run(1);
    const by4 = run(4);
    const all = run(src.length);
    assert.deepEqual(by1, all);
    assert.deepEqual(by4, all);
    assert.equal(all.reasoning, 'plan step 1 more thought');
    assert.equal(all.content, 'answer with a < b and done');

    // Sticky mid-word heal
    const sp = new ThinkSplitter();
    sp.pushReasoning('checking param');
    sp.pushContent('eter value\n\nFinal answer');
    sp.flush();
    assert.equal(sp.totals().reasoning, 'checking parameter value\n\n');
    assert.equal(sp.totals().content, 'Final answer');
  });
});

describe('model ready gate (pre-send during load)', () => {
  it('allows pre-sending while loading and resolves waiters on ready', async () => {
    const gate = new ModelReadyGate();
    assert.equal(gate.canSend(), false);

    const t1 = gate.beginLoad({ message: 'default' });
    assert.equal(gate.canSend(), true);
    assert.equal(gate.ready, false);
    assert.equal(gate.loading, true);
    assert.equal(gate.waitingLabel(), 'Waiting for model to load…');

    let resolved = false;
    const waiting = gate.waitUntilReady().then(() => { resolved = true; });
    assert.equal(gate.hasWaiters(), true);

    gate.onPhase(t1, { phase: 'loading_weights', percent: 45 });
    assert.equal(gate.waitingLabel(), 'Waiting for model to load… 45%');
    assert.equal(resolved, false);

    gate.onPhase(t1, { phase: 'warming', percent: 95 });
    assert.equal(gate.waitingLabel(), 'Warming up model…');

    gate.onPhase(t1, { phase: 'ready', percent: 100 });
    await waiting;
    assert.equal(resolved, true);
    assert.equal(gate.ready, true);
    assert.equal(gate.loading, false);
    assert.equal(gate.canSend(), true);
    assert.equal(gate.hasWaiters(), false);
  });

  it('keeps pre-sent waiters alive across a model switch and ignores stale load errors', async () => {
    const gate = new ModelReadyGate();
    const t1 = gate.beginLoad({ message: 'model A' });
    const waiter = gate.waitUntilReady();

    const t2 = gate.beginLoad({ message: 'model B' });
    assert.notEqual(t2, t1);
    assert.equal(gate.canSend(), true);

    // Late error from superseded model A must be ignored.
    assert.equal(gate.onPhase(t1, { phase: 'error', error: 'killed' }), false);
    assert.equal(gate.loading, true);
    assert.equal(gate.hasWaiters(), true);

    gate.onPhase(t2, { phase: 'ready', percent: 100 });
    await waiter;
    assert.equal(gate.ready, true);
  });

  it('rejects waiters on load error or AbortSignal cancellation', async () => {
    const gate = new ModelReadyGate();
    const t1 = gate.beginLoad();
    const ac = new AbortController();
    const abortedWaiter = gate.waitUntilReady(ac.signal);
    const errorWaiter = gate.waitUntilReady();

    ac.abort();
    await assert.rejects(abortedWaiter, (err) => err.name === 'AbortError');
    assert.equal(gate.hasWaiters(), true);

    gate.onPhase(t1, { phase: 'error', error: 'OOM' });
    await assert.rejects(errorWaiter, /Model failed to load: OOM/);
    assert.equal(gate.canSend(), false);
    assert.equal(gate.hasWaiters(), false);
  });

  it('reconciles status polls without letting an old server falsely resolve an active local switch', async () => {
    const gate = new ModelReadyGate();
    const t1 = gate.beginLoad({ message: 'switching to B' });
    let resolved = false;
    const waiter = gate.waitUntilReady().then(() => { resolved = true; });

    // Old server A is still healthy during stopping_old while local SSE load is active.
    assert.equal(
      gate.syncFromStatus({ probe: { ok: true }, phase: 'ready', starting: false }, { hasActiveLocalLoad: true }),
      false
    );
    await Promise.resolve();
    assert.equal(resolved, false);
    assert.equal(gate.ready, false);

    // After local load finishes or in another tab observing a server-side load:
    const tab2 = new ModelReadyGate();
    tab2.syncFromStatus({ probe: { ok: false }, phase: 'loading_weights', percent: 60, starting: true }, { hasActiveLocalLoad: false });
    assert.equal(tab2.canSend(), true);
    assert.equal(tab2.waitingLabel(), 'Waiting for model to load… 60%');
    const tab2Wait = tab2.waitUntilReady();

    tab2.syncFromStatus({ probe: { ok: true }, phase: 'ready', starting: false }, { hasActiveLocalLoad: false });
    await tab2Wait;
    assert.equal(tab2.ready, true);

    gate.onPhase(t1, { phase: 'ready', percent: 100 });
    await waiter;
    assert.equal(resolved, true);
  });
});

describe('settings cache freshness', () => {
  it('reloads when settings.json changes externally on disk', () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'localai-settings-'));
    process.env.DATA_DIR = tmpDir;
    delete require.cache[require.resolve('../interface/server/paths')];
    delete require.cache[require.resolve('../interface/server/settings')];
    const settingsStore = require('../interface/server/settings');
    try {
      settingsStore.save({ ...settingsStore.DEFAULTS, llama_port: 8081 });
      assert.equal(settingsStore.load().llama_port, 8081);
      const settingsPath = path.join(tmpDir, 'settings.json');
      const next = JSON.stringify({ ...settingsStore.DEFAULTS, llama_port: 9099 }, null, 2);
      fs.writeFileSync(settingsPath, next, 'utf8');
      const future = new Date(Date.now() + 2000);
      fs.utimesSync(settingsPath, future, future);
      assert.equal(settingsStore.load().llama_port, 9099);
    } finally {
      delete process.env.DATA_DIR;
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });
});

describe('TwIL Phase 1 & Phase 2 runtime markers & parallel single-stream orchestrator', () => {
  it('parses Phase 1 batched shortlist, J=24, and Phase 2 Double-DP4A shared-KV FlashAttention markers', () => {
    const rt = {};
    llama.updateRuntimeFromLogLine(rt,
      'TwIL: SVD-INT8 Q6_K LM-head shortlist active (sm_61, V=100352, K=4096, D=128, B_max=32, union_cap=32768, shortlist=4096)');
    llama.updateRuntimeFromLogLine(rt,
      'TwIL: DP4A batched decode active (sm_61, q4_K, J=24, fused_glu=1, soa32=1, split_k=1, regs=80, local=0B, smem=10752B)');
    llama.updateRuntimeFromLogLine(rt,
      'TwIL: AMBR-Hybrid bitplane Q4_K active (sm_61, level=1, lambda=0.008, zero-VRAM-overhead, 32B-sector-coalesced)');
    llama.updateRuntimeFromLogLine(rt,
      'TwIL: Double-DP4A shared-KV FlashAttention active (sm_61, kv=q8_0, W_cap=24, ncols1=20, ncols2=4, kv_rows=1, regs=96, local=0B, smem=39424B)');
    assert.equal(rt.twilAmbrActive, true);
    assert.equal(rt.twilAmbrLevel, 1);
    assert.equal(rt.twilAmbrLambda, 0.008);
    assert.equal(rt.twilShortlistK, 4096);
    assert.equal(rt.twilShortlistMaxB, 32);
    assert.equal(rt.twilShortlistUnionCap, 32768);
    assert.equal(rt.twilBatchJ, 24);
    assert.equal(rt.twilSharedKvFattn, true);
    assert.equal(rt.twilSharedKvType, 'q8_0');
    assert.equal(rt.twilSharedKvWCap, 24);
    assert.equal(rt.twilSharedKvRegs, 96);
    assert.equal(rt.twilSharedKvLocalBytes, 0);
    assert.equal(rt.twilSharedKvSmemBytes, 39424);

    // Strips inherited GGML_CUDA_TWIL_SHARED_KV_FATTN=0 so TwIL defaults cleanly.
    const env = llama.buildChildEnv({ GGML_CUDA_TWIL_SHARED_KV_FATTN: '0' }, 'bin', { isTwil: true, cudaDirs: [] });
    assert.equal(env.GGML_CUDA_TWIL_SHARED_KV_FATTN, undefined);
  });

  it('classifies prompts into Mode A, B, C, and safe Mode D fallbacks', () => {
    const pA = twilParallel.classifyPrompt({
      messages: [{ role: 'user', content: 'List the squares of the integers from 1 through 100, one per line.' }],
      max_tokens: 1024,
    }, { maxSlots: 32 });
    assert.equal(pA.mode, 'A');
    assert.equal(pA.branches, 32);
    assert.equal(pA.shards[0].start, 1);
    assert.equal(pA.shards.at(-1).end, 100);

    const pB24 = twilParallel.classifyPrompt({
      messages: [{ role: 'user', content: 'Write a detailed explanation of how rainbows form.' }],
      max_tokens: 2048,
    }, { maxSlots: 32 });
    assert.equal(pB24.mode, 'B');
    assert.equal(pB24.twoLevel, true);
    assert.equal(pB24.branches, 24);

    const pBMerge = twilParallel.classifyPrompt({
      messages: [{ role: 'user', content: 'Implement merge sort in JavaScript and explain its time complexity, space complexity, stability, iterative variant, and practical tradeoffs.' }],
      max_tokens: 2048,
    }, { maxSlots: 32 });
    assert.equal(pBMerge.mode, 'B');
    assert.equal(pBMerge.branches, 24);

    const pC = twilParallel.classifyPrompt({
      messages: [{ role: 'user', content: 'Prove why merge sort has O(n log n) worst-case complexity and verify edge cases.' }],
      max_tokens: 1024,
    }, { maxSlots: 32 });
    assert.equal(pC.mode, 'C');
    assert.ok(pC.branches >= 2 && pC.branches <= 6);

    // Safe Mode D bypasses: tool calls, atomic single-sentence prompts, low max_tokens, opt-out.
    assert.equal(twilParallel.classifyPrompt({
      messages: [{ role: 'user', content: 'Write a detailed explanation of how rainbows form.' }],
      tools: [{ type: 'function', function: { name: 'read_file' } }],
      max_tokens: 2048,
    }, { maxSlots: 32 }).mode, 'D');
    assert.equal(twilParallel.classifyPrompt({
      messages: [{ role: 'user', content: 'Explain rainbows in one sentence.' }],
      max_tokens: 512,
    }, { maxSlots: 32 }).mode, 'D');
    assert.equal(twilParallel.classifyPrompt({
      messages: [{ role: 'user', content: 'Write a detailed explanation of how rainbows form.' }],
      max_tokens: 100,
    }, { maxSlots: 32 }).mode, 'D');
    assert.equal(twilParallel.classifyPrompt({
      messages: [{ role: 'user', content: 'Write a detailed explanation of how rainbows form.' }],
      max_tokens: 2048,
      twil_parallel: false,
    }, { maxSlots: 32 }).mode, 'D');
  });

  it('executes Mode A concurrently and streams shards in strict logical order even when later shards finish first', async () => {
    let active = 0;
    let peakActive = 0;
    const srv = http.createServer((req, res) => {
      const chunks = [];
      req.on('data', (c) => chunks.push(c));
      req.on('end', () => {
        active++;
        peakActive = Math.max(peakActive, active);
        const body = JSON.parse(Buffer.concat(chunks).toString('utf8'));
        const isRaw = req.url === '/completion';
        const last = isRaw ? body.prompt : body.messages.at(-1).content;
        const m = /integers (\d+) through (\d+)/.exec(last);
        const lo = Number(m[1]);
        const hi = Number(m[2]);
        // Deliberately delay earlier shards more than later shards to prove strict logical ordering!
        const delayMs = Math.max(5, 45 - lo * 2);
        setTimeout(() => {
          active--;
          const lines = [];
          for (let n = lo; n <= hi; n++) lines.push(`${n}^2 = ${n * n}`);
          const text = lines.join('\n');
          if (body.stream) {
            res.writeHead(200, { 'Content-Type': 'text/event-stream' });
            const mid = Math.ceil(text.length / 2);
            if (isRaw) {
              res.write(`data: ${JSON.stringify({ content: text.slice(0, mid) })}\n\n`);
              res.write(`data: ${JSON.stringify({ content: text.slice(mid), stop: true, timings: { predicted_n: (hi - lo + 1) * 4, predicted_ms: delayMs, prompt_n: 12 } })}\n\n`);
            } else {
              res.write(`data: ${JSON.stringify({ choices: [{ delta: { content: text.slice(0, mid) } }] })}\n\n`);
              res.write(`data: ${JSON.stringify({ choices: [{ delta: { content: text.slice(mid) } }], timings: { predicted_n: (hi - lo + 1) * 4, predicted_ms: delayMs, prompt_n: 20 } })}\n\n`);
              res.write('data: [DONE]\n\n');
            }
            res.end();
          } else {
            res.writeHead(200, { 'Content-Type': 'application/json' });
            res.end(JSON.stringify(isRaw
              ? { content: text, timings: { predicted_n: (hi - lo + 1) * 4, predicted_ms: delayMs, prompt_n: 12 } }
              : { choices: [{ message: { content: text } }], timings: { predicted_n: (hi - lo + 1) * 4, predicted_ms: delayMs, prompt_n: 20 } }));
          }
        }, delayMs);
      });
    });
    await new Promise((r) => srv.listen(0, '127.0.0.1', r));
    const { port } = srv.address();

    try {
      const sseChunks = [];
      let ended = false;
      const fakeRes = {
        headersSent: false,
        writableEnded: false,
        writeHead() { this.headersSent = true; },
        write(c) { sseChunks.push(String(c)); },
        end() { ended = true; this.writableEnded = true; },
      };

      const result = await twilParallel.runParallelChat({
        port,
        payload: {
          messages: [{ role: 'user', content: 'List the squares of the integers from 1 through 16, one per line.' }],
          max_tokens: 512,
          stream: true,
        },
        req: null,
        res: fakeRes,
        maxSlots: 8,
        enabled: true,
      });

      assert.equal(result.handled, true);
      assert.equal(ended, true);
      assert.equal(result.plan.mode, 'A');
      assert.ok(peakActive >= 4, `Expected concurrent fan-out >= 4, got ${peakActive}`);
      assert.ok(result.twilMeta.effective_tps > 0);

      // Reconstruct streamed content and verify strict 1..16 order!
      const reconstructed = sseChunks
        .filter((c) => c.startsWith('data: {'))
        .map((c) => JSON.parse(c.slice(6)).choices?.[0]?.delta?.content || '')
        .join('');
      const expected = Array.from({ length: 16 }, (_, i) => `${i + 1}^2 = ${(i + 1) ** 2}`).join('\n');
      assert.equal(reconstructed, expected);
    } finally {
      await new Promise((r) => srv.close(r));
    }
  });

  it('executes Mode B hierarchical tree fork and falls back cleanly when outline parsing yields <2 headings', async () => {
    let failOutline = false;
    const srv = http.createServer((req, res) => {
      const chunks = [];
      req.on('data', (c) => chunks.push(c));
      req.on('end', () => {
        const body = JSON.parse(Buffer.concat(chunks).toString('utf8'));
        const isRaw = req.url === '/completion';
        const last = isRaw ? body.prompt : body.messages.at(-1).content;
        const reply = (content, predN, promptN) => {
          res.writeHead(200, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify(isRaw
            ? { content, timings: { predicted_n: predN, predicted_ms: 10, prompt_n: promptN } }
            : { choices: [{ message: { content } }], timings: { predicted_n: predN, predicted_ms: 10, prompt_n: promptN } }));
        };
        if (last.includes('major sections')) {
          const content = failOutline
            ? 'No headings here.'
            : (isRaw ? 'Refraction\n2. Dispersion\n3. Reflection\n4. Geometry' : '1. Refraction\n2. Dispersion\n3. Reflection\n4. Geometry');
          return reply(content, 16, 20);
        }
        if (last.includes('sub-headings')) {
          return reply(isRaw ? 'Entry\n2. Exit' : '1. Entry\n2. Exit', 8, 30);
        }
        const m = isRaw ? /## (\d+)\. ([^\n]+)/.exec(last) : /section (\d+) \("([^"]+)"\)/.exec(last);
        const bodyText = m ? `Content for section ${m[1]} (${m[2]}).` : 'Fallback.';
        return reply(bodyText, 12, 40);
      });
    });
    await new Promise((r) => srv.listen(0, '127.0.0.1', r));
    const { port } = srv.address();

    try {
      // 1) Normal Mode B 2-level tree fork (stream: false JSON)
      let jsonBody = '';
      const resOk = {
        headersSent: false,
        writableEnded: false,
        writeHead() { this.headersSent = true; },
        write(c) { jsonBody += String(c); },
        end(c) { if (c) jsonBody += String(c); this.writableEnded = true; },
      };
      const out = await twilParallel.runParallelChat({
        port,
        payload: {
          messages: [{ role: 'user', content: 'Write a detailed explanation of how rainbows form.' }],
          max_tokens: 1024,
          stream: false,
        },
        req: null,
        res: resOk,
        maxSlots: 16,
        enabled: true,
      });
      assert.equal(out.handled, true);
      assert.equal(out.plan.mode, 'B');
      assert.equal(out.twilMeta.branches, 8);
      assert.ok(out.twilMeta.decode_tps > 0);
      assert.equal(Number.isFinite(out.twilMeta.prefill_ms), true);
      const parsed = JSON.parse(jsonBody);
      assert.match(parsed.choices[0].message.content, /## 1\. Refraction — Entry/);
      assert.match(parsed.choices[0].message.content, /## 8\. Geometry — Exit/);
      assert.ok(parsed.timings.predicted_per_second > 0);

      // 2) Graceful fallback when Level-1 produces no parseable headings (must NOT write headers!)
      failOutline = true;
      const resFb = {
        headersSent: false,
        writableEnded: false,
        writeHead() { this.headersSent = true; },
        write() {},
        end() { this.writableEnded = true; },
      };
      const fb = await twilParallel.runParallelChat({
        port,
        payload: {
          messages: [{ role: 'user', content: 'Write a detailed explanation of how rainbows form.' }],
          max_tokens: 1024,
          stream: true,
        },
        req: null,
        res: resFb,
        maxSlots: 16,
        enabled: true,
      });
      assert.equal(fb.handled, false);
      assert.equal(resFb.headersSent, false);
    } finally {
      await new Promise((r) => srv.close(r));
    }
  });
});

describe('Inkling 2 Mini 100%-lossless profile, VRAM planner & launch integration', () => {
  it('matches inkling2_loop metadata and filename while excluding TwIL and DSpark sidecars', () => {
    assert.equal(inkling2.matches({ architecture: 'inkling2_loop' }, '/models/custom.gguf'), true);
    assert.equal(inkling2.matches(null, 'D:\\models\\Inkling-2-Mini-UD-Q4_K_M.gguf'), true);
    assert.equal(inkling2.matches(null, 'D:\\models\\TwIL-8B-Q4_K_M-balanced.gguf'), false);
    assert.equal(inkling2.matches({ architecture: 'inkling2_loop' }, 'D:\\models\\TwIL-8B-Q4_K_M-balanced.gguf'), false);
    assert.equal(inkling2.matches(null, 'D:\\models\\dspark-inkling2-mini-bf16.gguf'), false);
    assert.equal(inkling2.matches({ architecture: 'llama' }, '/models/Generic-8B.gguf'), false);
  });

  it('computes exact hybrid iSWA F16 KV, calibrated compute buffer, and safe WDDM caps', () => {
    // 8*8192 + 40*ceil256(1280) = 65536 + 51200 = 116736; *4096/1048576 = 456 + 15 = 471 MiB
    assert.equal(inkling2.estimateF16KvMib(8192, 256), 471);
    assert.equal(inkling2.estimateF16KvMib(4096, 256), 343);
    assert.equal(inkling2.estimateF16KvMib(8192, 1024), 591);
    assert.equal(inkling2.estimateF16KvMib(8192, 2048), 751);

    assert.equal(inkling2.estimateComputeMib(1024, true, true), 1028);
    assert.equal(inkling2.estimateComputeMib(2048, true, true), 1228);
    assert.equal(inkling2.estimateComputeMib(1024, true, false), 928);
    assert.equal(inkling2.estimateComputeMib(256, false, true), 428);
    assert.equal(inkling2.estimateComputeMib(256, false, false), 328);

    assert.equal(inkling2.safeWddmCapMib(6300, 8192), 5900);
    assert.equal(inkling2.safeWddmCapMib(7400, 8192), 7000);
    assert.equal(inkling2.safeWddmCapMib(8000, 8192), 7208);
    assert.equal(inkling2.safeWddmCapMib(null, null), 5500);
  });

  it('covers all 12 core banks in 8 GiB WDDM VRAM via dyn12 with zero spill, plus static fallback & high-VRAM promotion', () => {
    // Busy Win11 (6,300 MiB free on 8 GiB card): dyn12 covers all 12 core banks safely under free - 400
    const p6300 = inkling2.chooseGpuPlan({ freeVramMib: 6300, totalVramMib: 8192, ctx: 8192 });
    assert.equal(p6300.mode, 'dyn12');
    assert.equal(p6300.kvType, 'f16');
    assert.equal(p6300.coreN, 0);
    assert.equal(p6300.opOffload, true);
    assert.equal(p6300.ubatch, 1024);
    assert.equal(p6300.batch, 2048);
    assert.ok(p6300.moeCacheMib >= 2800, `expected >=2800 MiB dedicated cache at 6300 free, got ${p6300.moeCacheMib}`);
    assert.equal(p6300.moeCacheCpuShare, 0.0);
    assert.equal(p6300.estBorrowMib, 510);
    assert.ok(p6300.estSlotsPerBank >= 64);
    assert.ok(p6300.estCudaMib <= 6300 - 400, `estCudaMib=${p6300.estCudaMib} exceeded safe WDDM cap 5900`);
    assert.equal(p6300.moeOt, 'blk\\.\\d+\\.ffn_.*_exps\\.=CPU,token_embd\\.weight=CPU');

    // Clean Win11 (7,400 MiB free on 8 GiB card): >=4000 MiB dedicated cache + borrow
    const p7400 = inkling2.chooseGpuPlan({ freeVramMib: 7400, totalVramMib: 8192, ctx: 8192 });
    assert.equal(p7400.mode, 'dyn12');
    assert.equal(p7400.coreN, 0);
    assert.ok(p7400.moeCacheMib >= 4000, `expected >=4000 MiB dedicated cache at 7400 free, got ${p7400.moeCacheMib}`);
    assert.ok(p7400.estSlotsPerBank >= 85);
    assert.ok(p7400.estCudaMib <= 7400 - 400, `estCudaMib=${p7400.estCudaMib} exceeded safe WDDM cap 7000`);

    // Explicit static mode packs non-spilling coreN with --op-offload -ub 1024
    const pStatic6300 = inkling2.chooseGpuPlan({ freeVramMib: 6300, totalVramMib: 8192, ctx: 8192, mode: 'static' });
    assert.equal(pStatic6300.mode, 'static');
    assert.equal(pStatic6300.coreN, 5);
    assert.equal(pStatic6300.moeCacheMib, 0);
    assert.ok(pStatic6300.estCudaMib <= 5900);

    // High-VRAM GPU (16 GiB) auto-promotes cleanly to static 12/12 core layers with --op-offload
    const p16g = inkling2.chooseGpuPlan({ freeVramMib: 15000, ctx: 8192 });
    assert.equal(p16g.mode, 'static');
    assert.equal(p16g.coreN, 12);
    assert.equal(p16g.opOffload, true);
    assert.equal(p16g.moeCacheMib, 0);

    // Optional BF16 DSpark (774 MiB) activates in auto mode when >=2048 MiB dedicated cache remains
    const pDs7000 = inkling2.chooseGpuPlan({ freeVramMib: 7000, totalVramMib: 8192, ctx: 8192, dsparkPath: '/m/dspark-inkling2.gguf', specMode: 'auto' });
    assert.equal(pDs7000.useDspark, true);
    assert.equal(pDs7000.mode, 'dyn12');
    assert.equal(pDs7000.kvType, 'f16');
    assert.ok(pDs7000.estCudaMib <= 7000 - 400);

    const pDsTight = inkling2.chooseGpuPlan({ freeVramMib: 5800, totalVramMib: 8192, ctx: 8192, dsparkPath: '/m/dspark-inkling2.gguf', specMode: 'auto' });
    assert.equal(pDsTight.useDspark, false);
    assert.equal(pDsTight.specMode, 'ngram');

    // Verify exact static -ot regex keeps [6..6+coreN-1] on GPU and pins prelude/uncached core/epilogue/token_embd to CPU
    const reCore5 = new RegExp(pStatic6300.moeOt.split(',')[0].replace('=CPU', ''));
    assert.equal(reCore5.test('blk.5.ffn_gate_exps.weight'), true);
    assert.equal(reCore5.test('blk.6.ffn_gate_exps.weight'), false);
    assert.equal(reCore5.test('blk.10.ffn_up_exps.weight'), false);
    assert.equal(reCore5.test('blk.11.ffn_down_exps.weight'), true);
    assert.equal(reCore5.test('blk.23.ffn_down_exps.weight'), true);
    assert.ok(pStatic6300.moeOt.includes('token_embd\\.weight=CPU'));
  });

  it('emits 100%-lossless dyn12 args, clean env, MoE cache VRAM telemetry & skips blind adoption', async () => {
    assert.equal(DEFAULTS.inkling2_spec_mode, 'ngram');
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'inkling2-'));
    const modelPath = path.join(dir, 'Inkling-2-Mini-UD-Q4_K_M.gguf');
    const dsparkPath = path.join(dir, 'dspark-inkling2-mini-bf16.gguf');
    try {
      fs.writeFileSync(modelPath, Buffer.alloc(2 * 1024 * 1024));
      fs.writeFileSync(dsparkPath, Buffer.alloc(2 * 1024 * 1024));

      // llama.adoptIfMatching must NEVER blindly adopt a stale server for Inkling 2 Mini
      assert.equal(await llama.adoptIfMatching(DEFAULTS, modelPath), null);

      // models.scan marks isInkling2Mini, hides DSpark sidecar, and reports lossless F16 KV hint
      const scanned = require('../interface/server/models').scan(dir, { contextSize: 8192, vramMib: 7000 });
      assert.equal(scanned.length, 1);
      assert.equal(scanned[0].isInkling2Mini, true);
      assert.equal(scanned[0].isTwil, false);
      assert.equal(scanned[0].offloadHint.kvType, 'f16');

      const dirtySettings = {
        ...DEFAULTS,
        context_size: 8192,
        threads: 8,
        extra_args: ['-ctk', 'q4_0', '-ctv', 'q4_0', '--moe-cache-mib', '512', '-dev', 'none', '--jinja'],
      };

      // Default dyn12 + specMode='ngram'
      const ngramArgs = llama.buildArgs(dirtySettings, modelPath, null, { freeVramMib: 6300, totalVramMib: 8192 });
      assert.equal(ngramArgs[ngramArgs.indexOf('-ctk') + 1], 'f16');
      assert.equal(ngramArgs[ngramArgs.indexOf('-ctv') + 1], 'f16');
      assert.equal(ngramArgs[ngramArgs.indexOf('-ub') + 1], '1024');
      assert.equal(ngramArgs[ngramArgs.indexOf('-b') + 1], '2048');
      assert.equal(ngramArgs[ngramArgs.indexOf('-t') + 1], '8');
      assert.equal(ngramArgs[ngramArgs.indexOf('-tb') + 1], '16');
      assert.equal(ngramArgs[ngramArgs.indexOf('--poll') + 1], '100');
      assert.equal(ngramArgs[ngramArgs.indexOf('-ngl') + 1], '99');
      assert.equal(ngramArgs[ngramArgs.indexOf('-fit') + 1], 'off');
      assert.equal(ngramArgs[ngramArgs.indexOf('--load-mode') + 1], 'none');
      assert.equal(ngramArgs.includes('--op-offload'), true);
      assert.equal(ngramArgs.includes('--no-op-offload'), false);
      assert.ok(Number(ngramArgs[ngramArgs.indexOf('--moe-cache-mib') + 1]) >= 2800);
      assert.equal(ngramArgs[ngramArgs.indexOf('--moe-cache-cpu-share') + 1], '0.0');
      assert.equal(ngramArgs[ngramArgs.indexOf('--spec-type') + 1], 'ngram-mod');
      assert.equal(ngramArgs[ngramArgs.indexOf('--spec-ngram-mod-n-match') + 1], '12');
      assert.equal(ngramArgs[ngramArgs.indexOf('--spec-ngram-mod-n-min') + 1], '3');
      assert.equal(ngramArgs[ngramArgs.indexOf('--spec-ngram-mod-n-max') + 1], '3');
      assert.doesNotMatch(ngramArgs.join(' '), /q4_0|q8_0|decode-k|shortlist|-dev none/i);

      // specMode='off' -> strict T=1 decode (no --spec-type)
      const offArgs = llama.buildArgs({ ...dirtySettings, inkling2_spec_mode: 'off' }, modelPath, null, { freeVramMib: 6300, totalVramMib: 8192 });
      assert.equal(offArgs.includes('--spec-type'), false);
      assert.equal(offArgs[offArgs.indexOf('-ctk') + 1], 'f16');

      // specMode='auto' with DSpark sidecar present -> ngram-mod,draft-dspark cascade
      const autoArgs = llama.buildArgs({ ...dirtySettings, inkling2_spec_mode: 'auto' }, modelPath, null, { freeVramMib: 7000, totalVramMib: 8192 });
      assert.equal(autoArgs[autoArgs.indexOf('--spec-type') + 1], 'ngram-mod,draft-dspark');
      assert.equal(autoArgs[autoArgs.indexOf('-md') + 1], dsparkPath);
      assert.equal(autoArgs[autoArgs.indexOf('-ngld') + 1], 'all');
      assert.equal(autoArgs[autoArgs.indexOf('--spec-draft-n-ubatch') + 1], '64');
      assert.equal(autoArgs[autoArgs.indexOf('--spec-draft-n-max') + 1], '3');
      assert.equal(autoArgs[autoArgs.indexOf('--spec-draft-sampling') + 1], 'greedy');

      // Env configuration strips all TwIL & legacy lossy vars (including LLAMA_MOE_DYN_*) and sets lossless dyn12 vars
      const env = llama.buildChildEnv({
        GGML_CUDA_TWIL_MMVQ: '9',
        GGML_CUDA_TWIL_AMBR: '1',
        GGML_CUDA_DISABLE_GRAPHS: '1',
        GGML_CUDA_DISABLE_FUSION: '1',
        LLAMA_MOE_DECODE_K_CORE: '2',
        LLAMA_MOE_DYN_TOP_P: '0.65',
        LLAMA_MOE_DYN_MIN_K: '2',
        LLAMA_MOE_CACHE_AFFINITY_BONUS: '0.06',
        LLAMA_MOE_CACHE_HIT_ONLY_MIN_WARM: '16',
        LLAMA_MOE_CACHE_FAST_WARM_ROUTE: '1',
        LLAMA_OUTPUT_SHORTLIST_K: '4096',
        LLAMA_INKLING_LOOP_PASSES: '2',
        LLAMA_INKLING_SKIP_MOE_PASS0: '1',
      }, 'bin', { isInkling2: true, cudaDirs: [] });
      assert.equal(env.GGML_CUDA_ALLOW_PASCAL_GRAPHS, '1');
      assert.equal(env.GGML_CUDA_ALLOW_PASCAL_FUSION, '1');
      assert.equal(env.GGML_CUDA_WDDM_SPIN_US, '2000');
      assert.equal(env.GGML_CUDA_D2H_STREAM, '0');
      assert.equal(env.GGML_SCHED_HOST_PREFETCH, '0');
      assert.equal(env.LLAMA_MOE_CACHE_LOOPED_ONLY, '1');
      assert.equal(env.LLAMA_MOE_CACHE_SINGLE_PASS, '1');
      assert.equal(env.GGML_CUDA_CACHE_SAME_STREAM, '1');
      assert.equal(env.LLAMA_MOE_CACHE_BORROW_TOKENS, '4');
      assert.equal(env.GGML_CUDA_CACHE_FILL_BLOCKS, '6');
      for (const banned of [
        'GGML_CUDA_TWIL_MMVQ', 'GGML_CUDA_TWIL_AMBR', 'GGML_CUDA_DISABLE_GRAPHS', 'GGML_CUDA_DISABLE_FUSION',
        'LLAMA_MOE_DECODE_K_CORE', 'LLAMA_MOE_DYN_TOP_P', 'LLAMA_MOE_DYN_MIN_K',
        'LLAMA_MOE_CACHE_AFFINITY_BONUS', 'LLAMA_MOE_CACHE_HIT_ONLY_MIN_WARM', 'LLAMA_MOE_CACHE_FAST_WARM_ROUTE',
        'LLAMA_OUTPUT_SHORTLIST_K', 'LLAMA_INKLING_LOOP_PASSES', 'LLAMA_INKLING_SKIP_MOE_PASS0',
      ]) {
        assert.equal(env[banned], undefined);
      }

      // Runtime parser tracks MoE cache VRAM and catches WDDM spill when cache pushes CUDA total over free VRAM
      const rt = llama.createRuntimeState({ freeMib: 6300, totalMib: 8192 });
      llama.updateRuntimeFromLogLine(rt, 'load_tensors: CUDA0 model buffer size = 1266.30 MiB');
      llama.updateRuntimeFromLogLine(rt, 'llama_kv_cache: CUDA0 KV buffer size = 591.00 MiB');
      llama.updateRuntimeFromLogLine(rt, 'llama_context: CUDA0 compute buffer size = 1028.00 MiB');
      llama.updateRuntimeFromLogLine(rt, 'llama_moe_cache: CUDA0 MoE cache size = 3584.00 MiB for 6561.01 MiB of host experts');
      assert.equal(rt.moeCacheMib, 3584);
      const spillHealth = llama.evaluateRuntimeHealth(rt);
      assert.ok(spillHealth.vramOverflowMib > 0);
      assert.match(spillHealth.warning, /VRAM overflow/i);
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });
});
