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
const models = require('../interface/server/models');
const { DEFAULTS } = require('../interface/server/settings');
const { AgentBridge } = require('../interface/server/agentBridge');
const presence = require('../interface/server/presence');
const prhVision = require('../interface/server/prhVision');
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
    assert.equal(b.isRisky('file_ops'), true);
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
    const p = b.runTurn({ text: 'hello', maxTokens: 512 });
    assert.equal(writes.length, 1);
    assert.equal(writes[0].max_tokens, 512);
    const turnId = writes[0].id;
    b._emit({ type: 'done', turn_id: turnId, content: 'hi' });
    const res = await p;
    assert.equal(res.content, 'hi');
    assert.ok(Date.now() - t0 < 30, 'event-driven runTurn should settle without 50ms poll delay');
  });

  it('rejects concurrent runTurn while a turn is already in progress', async () => {
    const b = new AgentBridge();
    const writes = [];
    b.status.running = true;
    b.proc = {
      stdin: { writable: true, write: (chunk) => writes.push(JSON.parse(chunk)) },
    };
    const p1 = b.runTurn({ text: 'first' });
    await assert.rejects(
      () => b.runTurn({ text: 'second' }),
      /turn already in progress/,
    );
    assert.equal(writes.length, 1);
    b._emit({ type: 'done', turn_id: writes[0].id, content: 'ok' });
    await p1;
  });

  it('rejects pre-aborted signal before writing op: turn', async () => {
    const b = new AgentBridge();
    const writes = [];
    b.status.running = true;
    b.proc = {
      stdin: { writable: true, write: (chunk) => writes.push(JSON.parse(chunk)) },
    };
    const ac = new AbortController();
    ac.abort();
    await assert.rejects(
      () => b.runTurn({ text: 'hello', signal: ac.signal }),
      /aborted/,
    );
    assert.equal(writes.length, 0);
    assert.equal(b._turnBusy, false);
  });

  it('isolates stale child process exit so it does not clobber replacement process', async () => {
    const tmpDir = fs.mkdtempSync(path.join(__dirname, '.tmp-bridge-'));
    const fakeAgent = path.join(tmpDir, 'fake_agent.js');
    fs.writeFileSync(fakeAgent, [
      'process.stdout.write(JSON.stringify({ type: "bridge_hello", live: true }) + "\\n");',
      'let buf = "";',
      'process.stdin.setEncoding("utf8");',
      'process.stdin.on("data", (c) => {',
      '  buf += c;',
      '  if (buf.includes("\\n")) {',
      '    process.stdout.write(JSON.stringify({ type: "ready", tools: ["read_file"], live: true }) + "\\n");',
      '  }',
      '});',
      'setInterval(() => {}, 1000);',
    ].join('\n'), 'utf8');
    const b = new AgentBridge();
    try {
      await b.start({
        pythonPath: process.execPath,
        agentPath: fakeAgent,
        url: 'http://127.0.0.1:8081/v1',
        ctx: 8192,
      });
      assert.equal(b.status.url, 'http://127.0.0.1:8081/v1');
      assert.equal(b.status.ctx, 8192);
      const oldProc = b.proc;
      const replacement = { stdin: { writable: true, write() {} }, exitCode: null, once() {}, kill() {} };
      const errors = [];
      b.onEvent((ev) => { if (ev.type === 'error') errors.push(ev); });
      b.proc = replacement;
      const exited = new Promise((resolve) => oldProc.once('exit', resolve));
      oldProc.kill();
      await exited;
      assert.equal(b.proc, replacement);
      assert.equal(b.status.running, true);
      assert.equal(errors.length, 0);
    } finally {
      b.proc = null;
      b._unwatch();
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('routes rslStatus and rslEvolve events and clears _turnBusy on rsl_done', async () => {
    const b = new AgentBridge();
    b.status.running = true;
    const writes = [];
    b.proc = {
      stdin: {
        writable: true,
        write(line) {
          const msg = JSON.parse(line);
          writes.push(msg);
          if (msg.op === 'rsl_status') {
            setImmediate(() => b._emit({ type: 'rsl_status', available: true, status: { generation: 2 } }));
          } else if (msg.op === 'rsl_evolve') {
            setImmediate(() => {
              b._emit({ type: 'rsl_start', rsl_id: msg.id, generations: msg.generations });
              b._emit({ type: 'rsl_event', rsl_id: msg.id, stage: 'generation_done', generation: 3 });
              b._emit({ type: 'rsl_done', rsl_id: msg.id, records: [{ generation: 3, promoted: true }], status: { generation: 3 } });
            });
          }
        },
      },
    };
    const st = await b.rslStatus();
    assert.equal(st.available, true);
    assert.equal(st.status.generation, 2);

    const seen = [];
    const done = await b.rslEvolve({ generations: 2, tasksPerGen: 3, emit: (ev) => seen.push(ev.type) });
    assert.equal(done.type, 'rsl_done');
    assert.equal(done.status.generation, 3);
    assert.deepEqual(seen, ['rsl_start', 'rsl_event', 'rsl_done']);
    assert.equal(b._turnBusy, false);
    assert.equal(writes[1].op, 'rsl_evolve');
    assert.equal(writes[1].generations, 2);
    assert.equal(writes[1].tasks_per_gen, 3);
  });

  it('starts and safely stops a timed neural enhancement pass with start/end report', async () => {
    const b = new AgentBridge();
    b.status.running = true;
    const writes = [];
    let activeRslId = null;
    b.proc = {
      stdin: {
        writable: true,
        write(line) {
          const msg = JSON.parse(line);
          writes.push(msg);
          if (msg.op === 'rsl_enhance') {
            activeRslId = msg.id;
            setImmediate(() => {
              b._emit({ type: 'rsl_start', rsl_id: msg.id, mode: 'enhance', duration_seconds: msg.duration_seconds });
              b._emit({ type: 'rsl_event', rsl_id: msg.id, stage: 'baseline_measured', start_value: 25.0, generation: 0 });
            });
          } else if (msg.op === 'rsl_stop') {
            setImmediate(() => {
              b._emit({
                type: 'rsl_done',
                rsl_id: activeRslId,
                mode: 'enhance',
                report: {
                  start_value: 25.0,
                  end_value: 75.0,
                  delta: 50.0,
                  start_passed: 1,
                  end_passed: 3,
                  eval_total: 4,
                  start_generation: 0,
                  end_generation: 2,
                  generations_attempted: 2,
                  generations_promoted: 2,
                  stop_reason: 'stopped',
                  stopped_safely: true,
                  elapsed_seconds: 12.4,
                },
              });
            });
          }
        },
      },
    };

    const seen = [];
    let resolveDone;
    const doneP = new Promise((r) => { resolveDone = r; });
    const off = b.onRslEvent((ev) => {
      seen.push(ev.type);
      if (ev.type === 'rsl_done') resolveDone(ev);
    });

    const snap = b.startEnhancementPass({ durationSeconds: 180, tasksPerGen: 3 });
    assert.equal(snap.running, true);
    assert.equal(b._rslBusy, true);
    assert.equal(b._turnBusy, true);
    assert.equal(writes[0].op, 'rsl_enhance');
    assert.equal(writes[0].duration_seconds, 180);

    // Wait a tick for start + baseline events, then trigger safe stop
    await new Promise((r) => setTimeout(r, 15));
    assert.equal(b.rslLiveState().startValue, 25.0);

    const stopRes = b.stopEnhancementPass();
    assert.equal(stopRes.stopping, true);
    assert.equal(writes[1].op, 'rsl_stop');

    const doneEv = await doneP;
    off();
    assert.equal(doneEv.report.start_value, 25.0);
    assert.equal(doneEv.report.end_value, 75.0);
    assert.equal(doneEv.report.delta, 50.0);
    assert.equal(b._rslBusy, false);
    assert.equal(b._turnBusy, false);
    assert.equal(b.rslLiveState().running, false);
    assert.equal(b.rslLiveState().report.end_value, 75.0);
    assert.ok(seen.includes('rsl_stopping'));

    // Switching models sends set_model and clears stale report from the previous model
    b._rslLive.modelId = '/models/TwIL-8B-Q4_K_M-balanced.gguf';
    b.setModel('/models/Inkling-2-Mini-UD-Q4_K_M.gguf');
    assert.equal(writes[2].op, 'set_model');
    assert.equal(writes[2].model_id, '/models/Inkling-2-Mini-UD-Q4_K_M.gguf');
    assert.equal(b.status.modelId, '/models/Inkling-2-Mini-UD-Q4_K_M.gguf');
    assert.equal(b.rslLiveState().report, null);
  });
});

describe('llama Vulkan launch environment & args', () => {
  it('defaults to the Vulkan llama-server build and Vulkan0 device with no model-specific overrides', () => {
    assert.match(DEFAULTS.llama_server_path, /llama\.cpp[\\/]+build-vulkan[\\/]+bin[\\/]+llama-server(?:\.exe)?$/);
    assert.equal(DEFAULTS.vulkan_device, 'Vulkan0');
    assert.equal(DEFAULTS.spec_decode, 'none');
    assert.equal(DEFAULTS.ubatch_size, 512);
    assert.equal(DEFAULTS.kv_cache_type, 'f16');
    assert.equal('twil_parallel_single_stream' in DEFAULTS, false);
    assert.equal('twil_ambr' in DEFAULTS, false);
    assert.equal('inkling2_spec_mode' in DEFAULTS, false);

    // Previously custom-handled models now use the exact same uniform Vulkan auto-fit args.
    for (const modelPath of [
      '/models/Generic-Model-Q4_K_M.gguf',
      '/models/TwIL-8B-Q4_K_M-balanced.gguf',
      '/models/Inkling-2-Mini-UD-Q4_K_M.gguf',
    ]) {
      const args = llama.buildArgs({ ...DEFAULTS, gpu_layers: 'auto', context_size: 8192 }, modelPath, null);
      assert.equal(args[args.indexOf('--device') + 1], 'Vulkan0');
      assert.equal(args[args.indexOf('-ngl') + 1], 'auto');
      assert.equal(args[args.indexOf('-fit') + 1], 'on');
      assert.equal(args[args.indexOf('-fitc') + 1], '8192');
      assert.equal(args[args.indexOf('-fitt') + 1], '256');
      assert.equal(args[args.indexOf('-ub') + 1], '512');
      assert.equal(args[args.indexOf('-ctk') + 1], 'f16');
      assert.equal(args[args.indexOf('-ctv') + 1], 'f16');
      assert.equal(args[args.indexOf('-fa') + 1], 'on');
      assert.equal(args[args.indexOf('--checkpoint-min-step') + 1], '512');
      assert.equal(args[args.indexOf('--cache-reuse') + 1], '256');
      assert.equal(args.includes('--spec-type'), false);
    }

    // Speculative decoding can be opted in via setting or overridden cleanly in extra_args (no mixing).
    const cudaServer = DEFAULTS.llama_server_path.replace('build-vulkan', 'build-cuda-inkling2');
    const cudaArgs = llama.buildArgs(
      { ...DEFAULTS, llama_server_path: cudaServer, vulkan_device: 'Vulkan0' },
      '/models/m.gguf',
      null
    );
    assert.equal(cudaArgs.includes('--device'), false);

    const optInSpecArgs = llama.buildArgs({ ...DEFAULTS, spec_decode: 'ngram-mod' }, '/models/m.gguf', null);
    assert.equal(optInSpecArgs[optInSpecArgs.indexOf('--spec-type') + 1], 'ngram-mod');
    assert.equal(optInSpecArgs[optInSpecArgs.indexOf('--spec-ngram-mod-n-match') + 1], '12');
    assert.equal(optInSpecArgs[optInSpecArgs.indexOf('--spec-ngram-mod-n-min') + 1], '3');
    assert.equal(optInSpecArgs[optInSpecArgs.indexOf('--spec-ngram-mod-n-max') + 1], '6');

    const customSpecArgs = llama.buildArgs(
      { ...DEFAULTS, spec_decode: 'ngram-mod', extra_args: ['--jinja', '--spec-type', 'draft-mtp', '--spec-draft-n-max', '1'] },
      '/models/m.gguf',
      null
    );
    assert.equal(customSpecArgs.filter((a) => a === '--spec-type').length, 1);
    assert.equal(customSpecArgs[customSpecArgs.indexOf('--spec-type') + 1], 'draft-mtp');

    // MoE models in auto mode default to fast --load-mode mmap, --no-warmup, and --no-op-offload.
    const moeMeta = {
      layers: 24, embeddingLength: 2304, headCount: 24, headCountKv: 8, keyLength: 128, valueLength: 128,
      slidingWindow: 1024, isMoE: true, expertCount: 128, expertUsed: 8,
    };
    const moeArgs = llama.buildArgs({ ...DEFAULTS, gpu_layers: 'auto' }, '/models/moe.gguf', null, { meta: moeMeta });
    assert.equal(moeArgs.includes('--no-op-offload'), true);
    assert.equal(moeArgs[moeArgs.indexOf('--load-mode') + 1], 'mmap');
    assert.equal(moeArgs.includes('--no-warmup'), true);
    assert.equal(moeArgs.includes('--moe-cache-fit'), true);

    // Explicit load_mode / skip_warmup settings and extra_args overrides are honored.
    const dioArgs = llama.buildArgs(
      { ...DEFAULTS, load_mode: 'dio', skip_warmup: false },
      '/models/moe.gguf',
      null,
      { meta: moeMeta }
    );
    assert.equal(dioArgs[dioArgs.indexOf('--load-mode') + 1], 'dio');
    assert.equal(dioArgs.includes('--no-warmup'), false);

    const overrideLmArgs = llama.buildArgs(
      { ...DEFAULTS, extra_args: ['--jinja', '-lm', 'none', '--warmup'] },
      '/models/moe.gguf',
      null,
      { meta: moeMeta }
    );
    assert.equal(overrideLmArgs.includes('--load-mode'), false);
    assert.equal(overrideLmArgs[overrideLmArgs.indexOf('-lm') + 1], 'none');
    assert.equal(overrideLmArgs.includes('--no-warmup'), false);
    assert.equal(overrideLmArgs.includes('--warmup'), true);

    // Generic looped MoE core-first placement: pins 1x outer experts to CPU, keeps token_embd
    // on GPU, and packs contiguous 3x looped-core layers into VRAM with -ngl 99 -fit off.
    const perLayer = {};
    for (let i = 0; i < 24; i++) perLayer[i] = 587.25;
    const loopedMeta = {
      ...moeMeta,
      loopStart: 6,
      loopEnd: 18,
      loopCount: 3,
      tensorLayout: {
        totalTensorMib: 15830,
        embeddingMib: 469.32,
        outputHeadMib: 469.31,
        hasSeparateOutputHead: true,
        denseNonEmbMib: 1266.29,
        routedExpertsMib: 14094.02,
        perLayerExpertMib: perLayer,
      },
    };
    const loopPlan = ggufMeta.planLoopedMoePlacement(loopedMeta, {
      freeVramMib: 7204,
      ctx: 8192,
      ctk: 'f16',
      ctv: 'f16',
      ubatchSize: 512,
    });
    assert.ok(loopPlan, 'expected looped-MoE core-first plan');
    assert.equal(loopPlan.offloadEmbeddingToCpu, false);
    assert.deepEqual(loopPlan.coreLayersGpu, [6, 7, 8, 9, 10, 11, 12]);
    assert.equal(loopPlan.cpuExpertLayers.includes(0), true);
    assert.equal(loopPlan.cpuExpertLayers.includes(23), true);
    assert.equal(loopPlan.cpuExpertLayers.includes(6), false);

    const loopedArgs = llama.buildArgs(
      { ...DEFAULTS, gpu_layers: 'auto', context_size: 8192 },
      '/models/any-looped-moe.gguf',
      null,
      { meta: loopedMeta, freeVramMib: 7204 }
    );
    assert.equal(loopedArgs[loopedArgs.indexOf('-ngl') + 1], '99');
    assert.equal(loopedArgs[loopedArgs.indexOf('-b') + 1], '2048');
    assert.equal(loopedArgs[loopedArgs.indexOf('-tb') + 1], '16');
    assert.equal(loopedArgs[loopedArgs.indexOf('-ub') + 1], '2048');
    assert.equal(loopedArgs[loopedArgs.indexOf('-fit') + 1], 'off');
    assert.equal(loopedArgs.includes('--op-offload'), true);
    assert.equal(loopedArgs.includes('--no-op-offload'), false);
    assert.equal(loopedArgs.filter((a) => a === '-ot').length, 1);
    const otVal = loopedArgs[loopedArgs.indexOf('-ot') + 1];
    assert.equal(otVal.includes('token_embd'), false);
    assert.ok(otVal.includes('ffn_.*_exps') && otVal.includes('(0|1|2|3|4|5|12|13|14|15|16|17|18|19|20|21|22|23)'));
    assert.equal(loopedArgs[loopedArgs.indexOf('--poll') + 1], '100');
    assert.equal(loopedArgs.includes('--moe-cache-fit'), false);

    // When VRAM easily holds the full looped MoE model, launch directly with -ngl 999 -fit off (skips ~5s -fit probing).
    const fullVramArgs = llama.buildArgs(
      { ...DEFAULTS, gpu_layers: 'auto', context_size: 8192 },
      '/models/any-looped-moe.gguf',
      null,
      { meta: loopedMeta, freeVramMib: 24000 }
    );
    assert.equal(fullVramArgs[fullVramArgs.indexOf('-ngl') + 1], '999');
    assert.equal(fullVramArgs[fullVramArgs.indexOf('-fit') + 1], 'off');
    assert.equal(fullVramArgs.includes('-ot'), false);
    assert.equal(fullVramArgs.includes('--moe-cache-fit'), false);
    assert.equal(fullVramArgs.includes('--no-op-offload'), false);

    // Dense models that fit in free VRAM use -ngl 999 -fit off + fast mmap load & throughput flags.
    const nanbeigeMeta = {
      layers: 22,
      embeddingLength: 3072,
      headCount: 48,
      headCountKv: 8,
      keyLength: 128,
      valueLength: 128,
      isMoE: false,
      tensorLayout: {
        totalTensorMib: 4225.56,
        embeddingMib: 517.17,
        denseNonEmbMib: 3708.39,
        routedExpertsMib: 0,
      },
    };
    const denseFullArgs = llama.buildArgs(
      { ...DEFAULTS, gpu_layers: 'auto', context_size: 8192 },
      '/models/Nanbeige4.3-3B-Q8_0.gguf',
      null,
      { meta: nanbeigeMeta, freeVramMib: 7200 }
    );
    assert.equal(denseFullArgs[denseFullArgs.indexOf('-ngl') + 1], '999');
    assert.equal(denseFullArgs[denseFullArgs.indexOf('-fit') + 1], 'off');
    assert.equal(denseFullArgs[denseFullArgs.indexOf('--load-mode') + 1], 'mmap');
    assert.equal(denseFullArgs.includes('--no-warmup'), true);
    assert.equal(denseFullArgs[denseFullArgs.indexOf('--poll') + 1], '100');
    assert.equal(denseFullArgs[denseFullArgs.indexOf('-b') + 1], '2048');

    // Custom ubatch_size / kv_cache_type and explicit extra_args overrides are honored.
    const q8Args = llama.buildArgs(
      { ...DEFAULTS, kv_cache_type: 'q8_0', ubatch_size: 128 },
      '/models/m.gguf',
      null
    );
    assert.equal(q8Args[q8Args.indexOf('-ub') + 1], '128');
    assert.equal(q8Args[q8Args.indexOf('-ctk') + 1], 'q8_0');
    assert.equal(q8Args[q8Args.indexOf('-ctv') + 1], 'q8_0');

    // Quantized V cache requires flash attention; disabling flash_attn falls back V to f16 safely.
    const noFaQ8Args = llama.buildArgs(
      { ...DEFAULTS, flash_attn: false, kv_cache_type: 'q8_0' },
      '/models/m.gguf',
      null
    );
    assert.equal(noFaQ8Args[noFaQ8Args.indexOf('-ctk') + 1], 'q8_0');
    assert.equal(noFaQ8Args[noFaQ8Args.indexOf('-ctv') + 1], 'f16');

    const extraKvUbArgs = llama.buildArgs(
      { ...DEFAULTS, extra_args: ['--jinja', '-ub', '256', '-fitt', '384', '--cache-type-k=q8_0', '-ctv', 'q8_0'] },
      '/models/m.gguf',
      null
    );
    assert.equal(extraKvUbArgs.filter((a) => a === '-ub').length, 1);
    assert.equal(extraKvUbArgs[extraKvUbArgs.indexOf('-ub') + 1], '256');
    assert.equal(extraKvUbArgs.filter((a) => a === '-fitt').length, 1);
    assert.equal(extraKvUbArgs[extraKvUbArgs.indexOf('-fitt') + 1], '384');
    assert.equal(extraKvUbArgs.includes('-ctk'), false);
    assert.equal(extraKvUbArgs.includes('--cache-type-k=q8_0'), true);
    assert.equal(extraKvUbArgs.filter((a) => a === '-ctv').length, 1);
    assert.deepEqual(
      llama.resolveKvCacheTypes({ ...DEFAULTS, extra_args: ['--cache-type-k=q8_0', '-ctv', 'q8_0'] }),
      { ctk: 'q8_0', ctv: 'q8_0' }
    );
    assert.deepEqual(
      llama.resolveKvCacheTypes({ ...DEFAULTS, kv_cache_type: 'f16' }),
      { ctk: 'f16', ctv: 'f16' }
    );

    // GGUF KV estimator defaults to f16/f16 and halves KV MiB for matched q8_0/q8_0.
    const sampleMeta = { layers: 32, embeddingLength: 4096, headCount: 32, headCountKv: 8, isMoE: true, expertCount: 8, expertUsed: 2 };
    const f16Kv = ggufMeta.estimateKvMib(sampleMeta, 8192);
    const q8Kv = ggufMeta.estimateKvMib(sampleMeta, 8192, 'q8_0', 'q8_0');
    assert.equal(f16Kv, 1024);
    assert.equal(q8Kv, 512);
    const moeFit = ggufMeta.estimateMoeGpuFit(sampleMeta, 8 * 1024 * 1024 * 1024, { contextSize: 8192 });
    assert.equal(moeFit.ctk, 'f16');
    assert.equal(moeFit.ctv, 'f16');
    assert.equal(moeFit.computeMarginMib, 256);

    // Setting vulkan_device='auto' omits --device; explicit extra_args -dev/--device overrides default.
    const autoDevArgs = llama.buildArgs({ ...DEFAULTS, vulkan_device: 'auto' }, '/models/m.gguf', null);
    assert.equal(autoDevArgs.includes('--device'), false);

    const customDevArgs = llama.buildArgs(
      { ...DEFAULTS, extra_args: ['--jinja', '-dev', 'Vulkan1'] },
      '/models/m.gguf',
      null
    );
    assert.equal(customDevArgs.includes('--device'), false);
    assert.equal(customDevArgs[customDevArgs.indexOf('-dev') + 1], 'Vulkan1');

    // Multimodal models skip --cache-reuse; explicit user overrides are honored.
    const mmArgs = llama.buildArgs(
      { ...DEFAULTS, extra_args: ['--jinja', '--checkpoint-min-step', '1024'] },
      '/models/Qwen3-VL.gguf',
      '/models/mmproj-Qwen3-VL.gguf'
    );
    assert.equal(mmArgs.includes('--cache-reuse'), false);
    assert.equal(mmArgs[mmArgs.indexOf('--checkpoint-min-step') + 1], '1024');
    assert.equal(mmArgs.filter((a) => a === '--checkpoint-min-step').length, 1);
  });

  it('preserves Windows Path case-insensitively without creating duplicate PATH keys and prepends Vulkan dirs', () => {
    const baseEnv = {
      Path: 'C:\\Windows\\System32;C:\\Custom\\Vulkan\\Bin',
    };
    const childEnv = llama.buildChildEnv(baseEnv, 'D:\\LocalAI\\llama.cpp\\build-vulkan\\bin', {
      platform: 'win32',
      vulkanDirs: ['C:\\VulkanSDK\\1.4.304.0\\Bin'],
    });
    assert.equal('PATH' in childEnv, false);
    assert.equal(
      childEnv.Path,
      'D:\\LocalAI\\llama.cpp\\build-vulkan\\bin;C:\\VulkanSDK\\1.4.304.0\\Bin;C:\\Windows\\System32;C:\\Custom\\Vulkan\\Bin'
    );
  });

  const u32 = (v) => { const b = Buffer.alloc(4); b.writeUInt32LE(v, 0); return b; };
  const u64 = (v) => { const b = Buffer.alloc(8); b.writeBigUInt64LE(BigInt(v), 0); return b; };
  const packStr = (s) => {
    const b = Buffer.from(s, 'utf8');
    return Buffer.concat([u64(b.length), b]);
  };

  it('reads GGUF header metadata and array-valued head_count while skipping tokenizer arrays', () => {
    const chunks = [
      Buffer.from('GGUF', 'utf8'),
      u32(3), u64(3), u64(3), // version=3, 3 tensors, 3 KVs
      // KV 1: general.architecture = granite
      packStr('general.architecture'), u32(8), packStr('granite'),
      // KV 2: granite.attention.head_count = [24, 24]
      packStr('granite.attention.head_count'), u32(9), u32(4), u64(2), u32(24), u32(24),
      // KV 3: tokenizer.ggml.tokens = ["a", "b"] (skipped)
      packStr('tokenizer.ggml.tokens'), u32(9), u32(8), u64(2), packStr('a'), packStr('b'),
    ];

    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'localai-gguf-'));
    try {
      const f = path.join(tmp, 'dense.gguf');
      fs.writeFileSync(f, Buffer.concat(chunks));
      const meta = ggufMeta.readGgufMeta(f, 1024 * 1024);
      assert.equal(meta.architecture, 'granite');
      assert.equal(meta.headCount, 24);
      assert.equal(meta.nTensors, 3);
      assert.equal(meta.isMoE, false);
      assert.equal(meta.tensorLayout, null);

      // Binary GGUF with full tensor table (including NVFP4 type 40 and untied output head)
      const moeChunks = [
        Buffer.from('GGUF', 'utf8'),
        u32(3), u64(3), u64(4),
        packStr('general.architecture'), u32(8), packStr('loopmoe'),
        packStr('loopmoe.block_count'), u32(4), u32(2),
        packStr('loopmoe.expert_count'), u32(4), u32(8),
        packStr('loopmoe.expert_used_count'), u32(4), u32(2),
        // Tensor 1: token_embd.weight [1024, 1024] Q8_0 (type 8)
        packStr('token_embd.weight'), u32(2), u64(1024), u64(1024), u32(8), u64(0),
        // Tensor 2: output.weight [1024, 1024] Q8_0 (type 8)
        packStr('output.weight'), u32(2), u64(1024), u64(1024), u32(8), u64(1024),
        // Tensor 3: blk.1.ffn_gate_exps.weight [1024, 1024, 8] NVFP4 (type 40: 9 B / 16 elems)
        packStr('blk.1.ffn_gate_exps.weight'), u32(3), u64(1024), u64(1024), u64(8), u32(40), u64(2048),
      ];
      const fMoe = path.join(tmp, 'loopmoe.gguf');
      fs.writeFileSync(fMoe, Buffer.concat(moeChunks));
      const moeMeta = ggufMeta.readGgufMeta(fMoe, 1024 * 1024);
      assert.equal(moeMeta.isMoE, true);
      assert.ok(moeMeta.tensorLayout);
      assert.equal(moeMeta.tensorLayout.hasSeparateOutputHead, true);
      assert.equal(moeMeta.tensorLayout.perLayerExpertMib[1], 4.5);
    } finally {
      fs.rmSync(tmp, { recursive: true, force: true });
    }
  });

  it('packs one extra Inkling projection only when the decode budget and launch support it', () => {
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'localai-inkling-'));
    try {
      // Reconstruct Inkling Mini's mixed-quant header without allocating its 15 GiB payload.
      const arch = 'inkling2_loop';
      const fields = {
        block_count: 24, embedding_length: 2304, expert_count: 128, expert_used_count: 8,
        'attention.head_count': 24, 'attention.head_count_kv': 8, 'attention.key_length': 128,
        'attention.value_length': 128, 'attention.sliding_window': 1024,
        'loop.start': 6, 'loop.end': 18, 'loop.count': 3,
      };
      const tensor = (name, dims, type) => Buffer.concat([
        packStr(name), u32(dims.length), ...dims.map(u64), u32(type), u64(0),
      ]);
      const tensors = [
        tensor('token_embd.weight', [2304, 201024], 8),
        tensor('output.weight', [2304, 201024], 8),
        tensor('other.weight', [797 * 256 * 1024], 0),
      ];
      for (let i = 0; i < 24; i++) {
        tensors.push(tensor(`blk.${i}.ffn_gate_up_exps.weight`, [2304, 2304, 128], i < 20 ? 40 : 13));
        tensors.push(tensor(`blk.${i}.ffn_down_exps.weight`, [1152, 2304, 128], i < 20 ? 40 : 8));
        tensors.push(tensor(`blk.${i}.ffn_down_exps.scale`, [128], 0));
      }
      const model = path.join(tmp, 'inkling.gguf');
      fs.writeFileSync(model, Buffer.concat([
        Buffer.from('GGUF'), u32(3), u64(tensors.length), u64(Object.keys(fields).length + 1),
        packStr('general.architecture'), u32(8), packStr(arch),
        ...Object.entries(fields).flatMap(([k, v]) => [packStr(`${arch}.${k}`), u32(4), u32(v)]),
        ...tensors,
      ]));
      const inkling = ggufMeta.readGgufMeta(model);
      const opts = { freeVramMib: 6756, ctx: 8192, ubatchSize: 2048 };
      const baseline = ggufMeta.planLoopedMoePlacement(inkling, opts);
      const plan = ggufMeta.planLoopedMoePlacement(inkling, { ...opts, inklingResidency: true });
      assert.equal(baseline.coreLayersGpu.length, 6);
      assert.equal(plan.coreLayersGpu.length, 7);
      assert.equal(plan.kvMib, 471);
      assert.ok(plan.projectedGpuMib + 256 <= opts.freeVramMib);
      const launch = (freeVramMib, settings = {}) => llama.buildArgs(
        { ...DEFAULTS, inkling_decode_residency: true, ...settings }, model, null, { freeVramMib },
      );
      const args = launch(6756);
      assert.equal(args[args.indexOf('-ub') + 1], '256');
      assert.equal(args[args.indexOf('-c') + 1], '8192');
      assert.ok(args.includes('--no-op-offload') && !args.includes('--op-offload'));
      assert.equal(args[args.indexOf('-ctk') + 1], 'f16');
      assert.equal(args[args.indexOf('-ctv') + 1], 'f16');
      const onCpu = (argv, name) => argv[argv.indexOf('-ot') + 1].split(',')
        .some((rule) => new RegExp(rule.split('=')[0]).test(name));
      assert.ok(onCpu(args, 'token_embd.weight'));
      assert.ok(!onCpu(args, 'output.weight'));
      for (const [free, gateCpu, downCpu] of [[6756, false, true], [6550, true, false], [6400, true, true]]) {
        const argv = launch(free);
        assert.equal(onCpu(argv, 'blk.13.ffn_gate_up_exps.weight'), gateCpu);
        assert.equal(onCpu(argv, 'blk.13.ffn_down_exps.weight'), downCpu);
        assert.equal(onCpu(argv, 'blk.13.ffn_down_exps.scale'), downCpu);
        assert.ok(onCpu(argv, 'blk.14.ffn_gate_up_exps.weight'));
        assert.ok(!onCpu(argv, 'blk.12.ffn_down_exps.weight'));
      }
      for (const settings of [{ inkling_decode_residency: false }, { kv_cache_type: 'q8_0' },
        { llama_server_path: '/unknown/llama-server' }, { parallel_slots: 2 }]) {
        assert.ok(launch(6756, settings).includes('--op-offload'));
      }
      const cudaServer = 'D:\\LocalAI\\llama.cpp\\build-cuda-inkling2\\bin\\llama-server.exe';
      const cuda = launch(6756, { llama_server_path: cudaServer });
      assert.ok(!cuda.includes('--device') && !cuda.includes('Vulkan0'));
      assert.ok(cuda.includes('--no-op-offload') && !cuda.includes('--op-offload'));
      assert.equal(cuda[cuda.indexOf('-ub') + 1], '256');
      assert.ok(onCpu(cuda, 'blk.13.ffn_gate_up_exps.weight'));
      assert.ok(!onCpu(cuda, 'blk.13.ffn_down_exps.weight'));
      const cudaPlan = ggufMeta.planLoopedMoePlacement(inkling, { ...opts, inklingResidency: true, backend: 'cuda' });
      assert.ok(cudaPlan.projectedGpuMib + 400 <= opts.freeVramMib);
      const cached = launch(6756, { llama_server_path: cudaServer, inkling_expert_cache_mib: 1280 });
      assert.equal(cached[cached.indexOf('--moe-cache-mib') + 1], '1280');
      assert.equal(cached[cached.indexOf('--moe-cache-cpu-share') + 1], '0.75');
      assert.ok(!cached.includes('--moe-cache-fit'));
      assert.ok(!onCpu(cached, 'output.weight'));
      for (let i = 0; i < 24; i++) {
        assert.ok(onCpu(cached, `blk.${i}.ffn_down_exps.weight`));
        assert.ok(onCpu(cached, `blk.${i}.ffn_gate_up_exps.weight`));
      }
      assert.deepEqual(launch(6756, { inkling_expert_cache_mib: 1280 }), args);
      for (const size of [32, 512.5, 5000]) {
        assert.throws(() => launch(6756, { llama_server_path: cudaServer, inkling_expert_cache_mib: size }),
          /Inkling expert cache/);
      }
      fs.writeFileSync(path.join(tmp, 'ggml-cuda.dll'), '');
      assert.deepEqual(launch(6756, { llama_server_path: path.join(tmp, 'llama-server.exe') }), cuda);
      const draft = path.join(tmp, 'dspark-Inkling-2-Mini-shortlist32k.gguf');
      const blocks = (enabled, server = DEFAULTS.llama_server_path) => llama.buildArgs(
        { ...DEFAULTS, llama_server_path: server, inkling_decode_residency: enabled,
          spec_decode: 'draft-dspark', draft_model: draft, spec_ctx_reserve: 0 },
        path.join(tmp, 'Inkling-2-Mini-UD-Q4_K_M.gguf'), null,
        { meta: inkling, freeVramMib: 6756, draftFileSizeBytes: 400 * 1024 * 1024 },
      );
      const dspark = blocks(true);
      assert.equal(dspark[dspark.indexOf('-md') + 1], draft);
      assert.equal(dspark[dspark.indexOf('--spec-type') + 1], 'draft-dspark');
      assert.equal(dspark[dspark.indexOf('--spec-draft-n-max') + 1], '3');
      assert.equal(dspark[dspark.indexOf('-c') + 1], '8192');
      assert.ok(dspark.includes('--no-op-offload'));
      assert.ok(!dspark.some((a) => a.includes('ngram-mod')));
      assert.ok(onCpu(dspark, 'blk.12.ffn_down_exps.weight'), 'reserve the draft before packing experts');
      const cudaDraft = blocks(true, cudaServer);
      assert.equal(cudaDraft[cudaDraft.indexOf('-md') + 1], draft);
      assert.equal(cudaDraft[cudaDraft.indexOf('--spec-draft-n-max') + 1], '3');
      assert.ok(cudaDraft.includes('--no-op-offload') && !cudaDraft.includes('--device'));
      assert.ok(onCpu(cudaDraft, 'blk.12.ffn_gate_up_exps.weight'));
      assert.ok(!blocks(false).includes('-md'));
    } finally {
      fs.rmSync(tmp, { recursive: true, force: true });
    }
  });

  it('parses Vulkan backend logs and detects silent CPU fallback and WDDM VRAM overflow', () => {
    const cacheRt = llama.createRuntimeState({ freeMib: 6756, totalMib: 8192 }, 'cuda');
    llama.updateRuntimeFromLogLine(cacheRt, 'load_tensors: CUDA0 model buffer size = 1266.29 MiB');
    llama.updateRuntimeFromLogLine(cacheRt, 'init: CUDA0 MoE cache size = 1276.25 MiB for 14094.02 MiB of host experts');
    assert.equal(cacheRt.totalGpuMib, 2542.54);
    const okRt = llama.createRuntimeState({ freeMib: 7600, totalMib: 8192, name: 'GTX 1070 Ti' });
    for (const line of [
      'ggml_vulkan: Found 1 Vulkan devices:',
      'ggml_vulkan: 0 = NVIDIA GeForce GTX 1070 Ti (NVIDIA) | uma: 0 | fp16: 1 | bf16: 0 | warp size: 32 | shared memory: 49152 | int dot: 1 | matrix cores: none',
      'llama_model_load_from_file_impl: using device Vulkan0 (NVIDIA GeForce GTX 1070 Ti) (0000:01:00.0) - 7420 MiB free',
      'load_tensors: offloaded 25/25 layers to GPU',
      'load_tensors:      Vulkan0 model buffer size =  6200.00 MiB',
      'load_tensors:  Vulkan_Host model buffer size =  7800.00 MiB',
      'llama_kv_cache:      Vulkan0 KV buffer size =   360.00 MiB',
      'llama_context:      Vulkan0 compute buffer size =   420.00 MiB',
    ]) {
      llama.updateRuntimeFromLogLine(okRt, line);
    }
    assert.equal(okRt.backend, 'vulkan');
    assert.equal(okRt.gpuDevices, 1);
    assert.equal(okRt.gpuDeviceName, 'NVIDIA GeForce GTX 1070 Ti');
    assert.equal(okRt.vramFreeMib, 7420);
    assert.equal(okRt.cpuModelMib, 7800);
    assert.equal(okRt.totalGpuMib, 6980);
    const okHealth = llama.evaluateRuntimeHealth(okRt);
    assert.equal(okHealth.cpuFallback, false);
    assert.equal(okHealth.vramOverflowMib, 0);
    assert.equal(okHealth.warning, null);

    const spillRt = llama.createRuntimeState({ freeMib: 6800, totalMib: 8192, name: 'GTX 1070 Ti' });
    for (const line of [
      'load_tensors: offloaded 25/25 layers to GPU',
      'load_tensors:      Vulkan0 model buffer size =  6600.00 MiB',
      'load_tensors:          CPU model buffer size =  7800.00 MiB',
      'llama_kv_cache:      Vulkan0 KV buffer size =   450.00 MiB',
      'llama_context:      Vulkan0 compute buffer size =   450.00 MiB',
    ]) {
      llama.updateRuntimeFromLogLine(spillRt, line);
    }
    const spillHealth = llama.evaluateRuntimeHealth(spillRt);
    assert.equal(spillHealth.cpuFallback, false);
    assert.ok(spillHealth.vramOverflowMib > 0);
    assert.match(spillHealth.warning, /VRAM overflow.*Vulkan0/i);

    const cpuRt = llama.createRuntimeState({ freeMib: 7600, totalMib: 8192, name: 'GTX 1070 Ti' });
    llama.updateRuntimeFromLogLine(cpuRt, 'load_tensors: offloaded 0/25 layers to GPU');
    llama.updateRuntimeFromLogLine(cpuRt, 'load_tensors: CPU model buffer size = 14000.00 MiB');
    const cpuHealth = llama.evaluateRuntimeHealth(cpuRt);
    assert.equal(cpuHealth.cpuFallback, true);
    assert.match(cpuHealth.warning, /0 layers on Vulkan/i);
  });

  it('parses CUDA backend logs cleanly, injects Pascal CUDA env defaults, and supports Nanbeige 2x loop + DFlash2 draft', () => {
    const cudaEnv = llama.buildChildEnv(
      { Path: 'C:\\Windows\\System32' },
      'D:\\LocalAI\\llama.cpp\\build-cuda-inkling2\\bin',
      { platform: 'win32', backend: 'cuda', cudaDirs: ['C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.8\\bin'] }
    );
    assert.equal(cudaEnv.GGML_CUDA_ALLOW_PASCAL_GRAPHS, '1');
    assert.equal(cudaEnv.GGML_CUDA_WDDM_SPIN_US, '2000');
    assert.equal(cudaEnv.GGML_CUDA_CACHE_SAME_STREAM, '1');
    assert.equal(cudaEnv.GGML_CUDA_CACHE_FILL_BLOCKS, '8');
    assert.equal(cudaEnv.LLAMA_SPEC_DFLASH_NGRAM_EXTEND, '1');
    assert.equal(cudaEnv.CUDA_CACHE_MAXSIZE, '2147483648');
    assert.equal(cudaEnv.CUDA_CACHE_DISABLE, '0');
    assert.match(cudaEnv.Path, /^D:\\LocalAI\\llama\.cpp\\build-cuda-inkling2\\bin;C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12\.8\\bin;/);

    const cudaRt = llama.createRuntimeState({ freeMib: 6219, totalMib: 8192, name: 'GTX 1070 Ti' }, 'cuda');
    for (const line of [
      'ggml_cuda_init: found 1 CUDA devices:',
      '  Device 0: NVIDIA GeForce GTX 1070 Ti, compute capability 6.1, VMM: yes',
      'load_tensors: offloaded 45/45 layers to GPU',
      'load_tensors:        CUDA0 model buffer size =  4225.56 MiB',
      'llama_kv_cache:      CUDA0 KV buffer size =   748.00 MiB',
      'llama_context:      CUDA0 compute buffer size =   320.00 MiB',
    ]) {
      llama.updateRuntimeFromLogLine(cudaRt, line);
    }
    assert.equal(cudaRt.backend, 'cuda');
    assert.equal(cudaRt.gpuDevices, 1);
    assert.equal(cudaRt.gpuDeviceName, 'NVIDIA GeForce GTX 1070 Ti');
    assert.equal(cudaRt.gpuModelMib, 4225.56);
    const cudaHealth = llama.evaluateRuntimeHealth(cudaRt);
    assert.equal(cudaHealth.cpuFallback, false);
    assert.equal(cudaHealth.warning, null);

    // Whole-model looped dense transformer (Nanbeige4.3-3B: 22 physical layers x num_loops=2 = 44 KV layers).
    const nanbeigeLooped = {
      architecture: 'nanbeige',
      layers: 22,
      loopCount: 2,
      loopStart: null,
      loopEnd: null,
      embeddingLength: 3072,
      headCount: 48,
      headCountKv: 8,
      keyLength: 128,
      valueLength: 128,
      isMoE: false,
      tensorLayout: {
        totalTensorMib: 4225.56,
        embeddingMib: 517.17,
        outputHeadMib: 517.17,
        hasSeparateOutputHead: true,
        denseNonEmbMib: 3708.39,
        routedExpertsMib: 0,
      },
    };
    const kvF16 = ggufMeta.estimateKvMib(nanbeigeLooped, 8192, 'f16', 'f16');
    const kvQ8 = ggufMeta.estimateKvMib(nanbeigeLooped, 8192, 'q8_0', 'q8_0');
    const kvQ51 = ggufMeta.estimateKvMib(nanbeigeLooped, 8192, 'q5_1', 'q5_1');
    assert.equal(kvF16, 1408);
    assert.equal(kvQ8, 704);
    assert.equal(kvQ51, 528);

    // Tight VRAM rescue: 5500 MiB free fits 3708 + 704 + 430 + 256 + 128 = 5226 MiB only by offloading untied token_embd.
    const tightPlan = ggufMeta.planDenseFullGpuLaunch(nanbeigeLooped, {
      freeVramMib: 5500,
      ctx: 8192,
      ctk: 'q8_0',
      ctv: 'q8_0',
      ubatchSize: 512,
    });
    assert.ok(tightPlan);
    assert.equal(tightPlan.offloadEmbeddingToCpu, true);
    assert.deepEqual(tightPlan.overrides, ['^token_embd\\.weight$=CPU']);

    // DFlash2 draft model pairing (prefers shortlist & Q4_K_M over Q8_0) + hybrid ngram-mod,draft-dflash2 + split KV in llama.buildArgs.
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'localai-dflash2-'));
    try {
      const targetPath = path.join(tmpDir, 'Nanbeige4.3-3B-Q6_K.gguf');
      const draftQ8Path = path.join(tmpDir, 'Nanbeige4.3-3B-DFlash2-Q8_0.gguf');
      const draftQ4Path = path.join(tmpDir, 'Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf');
      const draftShortlistPath = path.join(tmpDir, 'Nanbeige4.3-3B-Dflash2-Q4_K_M-shortlist32k.gguf');
      const stub = Buffer.alloc(3 * 1024 * 1024);
      fs.writeFileSync(targetPath, stub);
      fs.writeFileSync(draftQ8Path, stub);
      fs.writeFileSync(draftQ4Path, stub);
      fs.writeFileSync(draftShortlistPath, stub);
      const scanned = models.scan(tmpDir);
      assert.equal(scanned.length, 1);
      assert.equal(scanned[0].name, 'Nanbeige4.3-3B-Q6_K.gguf');
      assert.equal(scanned[0].draftModel, draftShortlistPath);
      assert.equal(scanned[0].draftSpecType, 'draft-dflash2');

      // Without shortlist present, Q4_K_M must win over Q8_0.
      fs.unlinkSync(draftShortlistPath);
      const scannedNoShortlist = models.scan(tmpDir);
      assert.equal(scannedNoShortlist[0].draftModel, draftQ4Path);

      const dfArgs = llama.buildArgs(
        {
          ...DEFAULTS,
          llama_server_path: 'D:\\LocalAI\\llama.cpp\\build-cuda-gp104\\bin\\llama-server.exe',
          gpu_layers: 'auto',
          context_size: 8192,
          kv_cache_type: 'q8_0/q5_1',
          spec_decode: 'ngram-mod,draft-dflash2',
          reasoning: 'off',
        },
        targetPath,
        null,
        { meta: nanbeigeLooped, freeVramMib: 6800, draftModelPath: draftQ4Path, draftFileSizeBytes: 500 * 1024 * 1024 }
      );
      assert.equal(dfArgs.includes('--device'), false);
      assert.equal(dfArgs[dfArgs.indexOf('-md') + 1], draftQ4Path);
      assert.equal(dfArgs[dfArgs.indexOf('--spec-type') + 1], 'ngram-mod,draft-dflash2');
      assert.equal(dfArgs[dfArgs.indexOf('--spec-ngram-mod-n-min') + 1], '8');
      assert.equal(dfArgs[dfArgs.indexOf('--spec-ngram-mod-n-max') + 1], '16');
      assert.equal(dfArgs[dfArgs.indexOf('-ngld') + 1], '99');
      assert.equal(dfArgs[dfArgs.indexOf('--spec-draft-n-max') + 1], '7');
      assert.equal(dfArgs[dfArgs.indexOf('-ctk') + 1], 'q8_0');
      assert.equal(dfArgs[dfArgs.indexOf('-ctv') + 1], 'q8_0');
      assert.equal(dfArgs[dfArgs.indexOf('-c') + 1], '8064');
      assert.equal(dfArgs[dfArgs.indexOf('-ctkd') + 1], 'q8_0');
      assert.equal(dfArgs[dfArgs.indexOf('-ctvd') + 1], 'q8_0');
      assert.equal(dfArgs[dfArgs.indexOf('-ngl') + 1], '999');
      assert.equal(dfArgs.includes('--reasoning'), false);

      // Explicit single draft-dflash2 still honored without ngram-mod.
      const pureDfArgs = llama.buildArgs(
        {
          ...DEFAULTS,
          llama_server_path: 'D:\\LocalAI\\llama.cpp\\build-cuda-gp104\\bin\\llama-server.exe',
          gpu_layers: 'auto',
          context_size: 8192,
          kv_cache_type: 'q5_1',
          spec_decode: 'draft-dflash2',
        },
        targetPath,
        null,
        { meta: nanbeigeLooped, freeVramMib: 6800, draftModelPath: draftQ4Path, draftFileSizeBytes: 500 * 1024 * 1024 }
      );
      assert.equal(pureDfArgs[pureDfArgs.indexOf('--spec-type') + 1], 'draft-dflash2');
      assert.equal(pureDfArgs.includes('--spec-ngram-mod-n-max'), false);

      const inklingTarget = path.join(tmpDir, 'Inkling-2-Mini-UD-Q4_K_M.gguf');
      const inklingDspark = path.join(tmpDir, 'dspark-Inkling-2-Mini-Q8_0.gguf');
      fs.writeFileSync(inklingTarget, stub);
      fs.writeFileSync(inklingDspark, stub);
      const inklingArgs = llama.buildArgs(
        {
          ...DEFAULTS,
          spec_decode: 'ngram-mod,draft-dflash2',
          draft_model: draftQ4Path,
          models_folder: tmpDir,
        },
        inklingTarget,
        null
      );
      assert.equal(inklingArgs[inklingArgs.indexOf('-md') + 1], inklingDspark);
      assert.equal(inklingArgs[inklingArgs.indexOf('--spec-type') + 1], 'ngram-mod,draft-dspark');
      assert.equal(inklingArgs[inklingArgs.indexOf('--spec-ngram-mod-n-min') + 1], '8');

      const inklingNoSidecarArgs = llama.buildArgs(
        {
          ...DEFAULTS,
          spec_decode: 'ngram-mod,draft-dflash2',
          draft_model: draftQ4Path,
        },
        '/models/Inkling-2-Mini-UD-Q4_K_M.gguf',
        null
      );
      assert.equal(inklingNoSidecarArgs[inklingNoSidecarArgs.indexOf('--spec-type') + 1], 'ngram-mod');
      assert.equal(inklingNoSidecarArgs.includes('-md'), false);
      assert.equal(inklingNoSidecarArgs[inklingNoSidecarArgs.indexOf('--spec-ngram-mod-n-min') + 1], '3');

      const inklingNgramOnlyFolderDraft = llama.buildArgs(
        { ...DEFAULTS, spec_decode: 'ngram-mod', models_folder: tmpDir },
        inklingTarget,
        null
      );
      assert.equal(inklingNgramOnlyFolderDraft[inklingNgramOnlyFolderDraft.indexOf('--spec-type') + 1], 'ngram-mod');
      assert.equal(inklingNgramOnlyFolderDraft.includes('-md'), false);
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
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

    assert.deepEqual(
      llama.parseWinTasklistOutput('INFO: No tasks are running which match the specified criteria.\r\n'),
      []
    );
    assert.deepEqual(
      llama.parseWinTasklistOutput([
        '"llama-server.exe","4120","Console","1","2,000,000 K"',
        `"llama-server.exe","${process.pid}","Console","1","100 K"`,
        '"node.exe","9999","Console","1","50,000 K"',
      ].join('\r\n')),
      [4120]
    );
  });

  it('persists GGUF header metadata to disk cache and invalidates on file change', () => {
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'localai-gguf-cache-'));
    const prevDataDir = process.env.DATA_DIR;
    process.env.DATA_DIR = path.join(tmp, 'data');
    try {
      const f = path.join(tmp, 'cached.gguf');
      // Include a large skipped fixed-size array (scores) and string array (tokens) across window bounds.
      const nTok = 4096;
      const tokChunks = [u32(8), u64(nTok)];
      for (let i = 0; i < nTok; i++) tokChunks.push(packStr(`t_${i}_piece`));
      const scoresChunk = Buffer.concat([u32(6), u64(nTok), Buffer.alloc(nTok * 4)]);
      const buildFile = (layers) => Buffer.concat([
        Buffer.from('GGUF', 'utf8'),
        u32(3), u64(0), u64(4),
        packStr('general.architecture'), u32(8), packStr('llama'),
        packStr('llama.block_count'), u32(4), u32(layers),
        packStr('tokenizer.ggml.scores'), u32(9), scoresChunk,
        packStr('tokenizer.ggml.tokens'), u32(9), ...tokChunks,
      ]);
      fs.writeFileSync(f, buildFile(32));
      ggufMeta.clearCache({ includeDisk: true });
      const m1 = ggufMeta.readGgufMeta(f);
      assert.equal(m1.layers, 32);
      ggufMeta.flushCache();

      // Simulate cold server restart: fresh module instance loads from disk cache.
      delete require.cache[require.resolve('../interface/server/ggufMeta')];
      const ggufMeta2 = require('../interface/server/ggufMeta');
      const m2 = ggufMeta2.readGgufMeta(f);
      assert.equal(m2.layers, 32);

      // External update changes mtime/content -> cache must invalidate and re-read.
      fs.writeFileSync(f, buildFile(40));
      const future = new Date(Date.now() + 5000);
      fs.utimesSync(f, future, future);
      const m3 = ggufMeta2.readGgufMeta(f);
      assert.equal(m3.layers, 40);
      ggufMeta2.clearCache({ includeDisk: true });
    } finally {
      if (prevDataDir === undefined) delete process.env.DATA_DIR;
      else process.env.DATA_DIR = prevDataDir;
      delete require.cache[require.resolve('../interface/server/ggufMeta')];
      fs.rmSync(tmp, { recursive: true, force: true });
    }
  });

  it('selectModel fast-adopts owned server and switches models without stalling', async () => {
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'localai-fast-select-'));
    const m1 = path.join(tmp, 'a.gguf');
    const m2 = path.join(tmp, 'b.gguf');
    fs.writeFileSync(m1, 'GGUF');
    fs.writeFileSync(m2, 'GGUF');
    const fakeSrv = path.join(tmp, 'fake-llama-server');
    fs.writeFileSync(fakeSrv, `#!/usr/bin/env node
      const http = require('http');
      const args = process.argv.slice(2);
      const port = Number(args[args.indexOf('--port') + 1]);
      const model = args[args.indexOf('-m') + 1];
      let ready = false;
      const srv = http.createServer((req, res) => {
        if (req.url === '/health') {
          if (!ready) { res.writeHead(503, { 'Content-Type': 'application/json' }); return res.end(JSON.stringify({ error: { message: 'Loading model' } })); }
          res.writeHead(200, { 'Content-Type': 'application/json' }); return res.end(JSON.stringify({ status: 'ok' }));
        }
        if (req.url === '/props') {
          res.writeHead(200, { 'Content-Type': 'application/json' }); return res.end(JSON.stringify({ model_path: model }));
        }
        res.writeHead(404); res.end();
      });
      srv.listen(port, '127.0.0.1', () => {
        setTimeout(() => {
          ready = true;
          process.stderr.write('main: server is listening on http://127.0.0.1:' + port + '\\n');
        }, 25);
      });
    `, { mode: 0o755 });

    const getFreePort = () => new Promise((resolve, reject) => {
      const s = http.createServer();
      s.listen(0, '127.0.0.1', () => {
        const p = s.address().port;
        s.close(() => resolve(p));
      });
      s.on('error', reject);
    });
    const port = await getFreePort();
    const prevState = { ...llama.state };
    const prevDataDir = process.env.DATA_DIR;
    process.env.DATA_DIR = path.join(tmp, 'data');
    llama.state.logPath = path.join(tmp, 'server.log');
    const s = { ...DEFAULTS, llama_server_path: fakeSrv, llama_port: port, models_folder: tmp };
    try {
      const r1 = await llama.selectModel(s, m1, null);
      assert.equal(r1.started, true);
      assert.ok(llama.state.child, 'owned child should be tracked');
      const pid1 = r1.pid;

      // Re-selecting same model adopts quickly via port probe and retains ownership of state.child.
      const tAdopt = Date.now();
      const rAdopt = await llama.selectModel(s, m1, null);
      assert.equal(rAdopt.adopted, true);
      assert.equal(rAdopt.pid, pid1);
      assert.ok(llama.state.child && llama.state.child.pid === pid1, 're-selecting owned model must preserve state.child');
      assert.ok(Date.now() - tAdopt < 500, 'same-model adopt should complete without process scan');

      // Switching to m2 must cleanly stop m1 and become ready quickly (not stall 15s).
      const tSwitch = Date.now();
      const r2 = await llama.selectModel(s, m2, null);
      assert.equal(r2.started, true);
      assert.notEqual(r2.pid, pid1);
      assert.equal(r2.props.model_path, m2);
      assert.ok(Date.now() - tSwitch < 3000, 'model switch should complete rapidly without 15s timeout');
    } finally {
      await llama.stopOwned();
      Object.assign(llama.state, prevState);
      if (prevDataDir === undefined) delete process.env.DATA_DIR;
      else process.env.DATA_DIR = prevDataDir;
      fs.rmSync(tmp, { recursive: true, force: true });
    }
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

describe('prhVision (PRH image bridge)', () => {
  const tinyPng = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==';

  it('replaces image_url parts with scene text blocks', () => {
    const msgs = [{
      role: 'user',
      content: [
        { type: 'text', text: 'What is this?' },
        { type: 'image_url', image_url: { url: tinyPng } },
      ],
    }];
    const out = prhVision.replaceImagesWithText(msgs, ['A red square on grass.']);
    assert.equal(out[0].content.length, 1);
    assert.equal(out[0].content[0].type, 'text');
    assert.match(out[0].content[0].text, /What is this\?/);
    assert.match(out[0].content[0].text, /Scene observation from image/);
    assert.match(out[0].content[0].text, /red square/);
  });

  it('refuses text-only models when bridge is off and images are present', async () => {
    const msgs = [{
      role: 'user',
      content: [{ type: 'image_url', image_url: { url: tinyPng } }],
    }];
    await assert.rejects(
      () => prhVision.applyPrhImageBridge(msgs, { prh_image_bridge: 'off' }, { visionLoaded: false }),
      (e) => e.code === 'VISION_REQUIRED',
    );
  });
});

describe('inkling2_bnl (Track2_BNL_MicroLoop_Full) GP104 planner & env', () => {
  it('plans 100%-VRAM GP104 launch with shared MLA KV and zero speculative decode', () => {
    const settingsMod = require('../interface/server/settings');
    const bnlMeta = {
      architecture: 'inkling2_bnl',
      layers: 16,
      embeddingLength: 2304,
      headCount: 24,
      headCountKv: 1,
      expertCount: 128,
      expertUsed: 8,
      isMoE: true,
      loopStart: 4,
      loopEnd: 12,
      loopCount: 3,
      microLoopCount: 3,
      microLoopFfnLength: 320,
      moeDeltaRank: 128,
      kvLoraRank: 384,
      qkRopeHeadDim: 64,
      kvSharedAcrossLoops: true,
      slidingWindow: 1024,
      slidingWindowPattern: 4,
      lmHeadSvdRank: 96,
      tensorLayout: {
        totalTensorMib: 2576.0,
        embeddingMib: 469.3,
        outputHeadMib: 381.9,
        hasSeparateOutputHead: true,
        denseNonEmbMib: 548.8,
        routedExpertsMib: 1557.9,
        perLayerExpertMib: {},
      },
    };
    assert.equal(ggufMeta.isInklingBnl(bnlMeta), true);
    const kv8k = ggufMeta.estimateKvMib(bnlMeta, 8192, 'q8_0', 'q4_0');
    assert.ok(kv8k >= 20 && kv8k <= 35, `expected ~27 MiB MLA KV, got ${kv8k}`);

    const plan = ggufMeta.planInklingBnlLaunch(bnlMeta, { freeVramMib: 6756, ctx: 8192 });
    assert.ok(plan);
    assert.equal(plan.offloadEmbeddingToCpu, true);
    assert.deepEqual(plan.overrides, ['^token_embd\\.weight$=CPU']);
    assert.ok(plan.projectedGpuMib <= 2650, `expected ~2554 MiB VRAM, got ${plan.projectedGpuMib}`);

    const args = llama.buildArgs(
      { ...settingsMod.DEFAULTS, llama_server_path: 'llama.cpp/build-cuda-gp104/bin/llama-server.exe' },
      '/tmp/Inkling-2-Mini-BNL.gguf',
      null,
      { meta: bnlMeta, freeVramMib: 6756 },
    );
    assert.equal(args[args.indexOf('-ngl') + 1], '999');
    assert.equal(args[args.indexOf('-fit') + 1], 'off');
    assert.equal(args[args.indexOf('-ub') + 1], '512');
    assert.ok(args.includes('^token_embd\\.weight$=CPU'));
    assert.equal(args.includes('--spec-type'), false);

    const env = llama.buildChildEnv({}, '/tmp/cuda', {
      backend: 'cuda',
      inklingBnl: { enabled: true, adaptiveGate: true, nucleusP: 0.96 },
    });
    assert.equal(env.GGML_CUDA_ALLOW_PASCAL_GRAPHS, '1');
    assert.equal(env.GGML_CUDA_BNL_MICROLOOP, '1');
    assert.equal(env.GGML_CUDA_BNL_SOA32, '1');
    assert.equal(env.GGML_CUDA_BNL_SVD_HEAD, '1');
    assert.equal(env.GGML_CUDA_BNL_AITKEN_GATE, '1');
    assert.equal(env.GGML_CUDA_BNL_NUCLEUS_P, '0.96');
  });

  it('start-inkling-bnl-gp104.cmd and apply-inkling-bnl-profile.js merge profile non-destructively', () => {
    const cmdText = fs.readFileSync(path.join(__dirname, '..', 'interface', 'start-inkling-bnl-gp104.cmd'), 'utf8');
    for (const token of [
      'apply-inkling-bnl-profile.js',
      'GGML_CUDA_ALLOW_PASCAL_GRAPHS=1',
      'GGML_CUDA_WDDM_SPIN_US=2000',
      'GGML_CUDA_BNL_MICROLOOP=1',
      'GGML_CUDA_BNL_SOA32=1',
      'GGML_CUDA_BNL_SVD_HEAD=1',
      'GGML_CUDA_BNL_AITKEN_GATE=1',
      'GGML_CUDA_BNL_NUCLEUS_P=0.96',
      'server\\index.js',
    ]) {
      assert.ok(cmdText.includes(token), `start-inkling-bnl-gp104.cmd missing ${token}`);
    }

    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'localai-bnl-cmd-'));
    const fakeServer = path.join(tmpDir, 'llama-server.exe');
    const fakeModel = path.join(tmpDir, 'Inkling-2-Mini-BNL.gguf');
    fs.writeFileSync(fakeServer, '', 'utf8');
    fs.writeFileSync(fakeModel, '', 'utf8');
    process.env.DATA_DIR = tmpDir;
    delete require.cache[require.resolve('../interface/server/paths')];
    delete require.cache[require.resolve('../interface/server/settings')];
    delete require.cache[require.resolve('../interface/scripts/apply-inkling-bnl-profile')];
    try {
      const settingsMod = require('../interface/server/settings');
      const { applyBnlProfile } = require('../interface/scripts/apply-inkling-bnl-profile');
      // Seed custom user preference that must survive profile application
      settingsMod.save({ ...settingsMod.DEFAULTS, temperature: 0.42, spec_decode: 'ngram-mod' });
      const res = applyBnlProfile({ model: fakeModel, server: fakeServer });
      assert.equal(res.serverPath, fakeServer);
      assert.equal(res.serverExists, true);
      assert.equal(res.selectedModel, fakeModel);
      assert.equal(res.saved.temperature, 0.42);
      assert.equal(res.saved.spec_decode, 'none');
      assert.equal(res.saved.kv_cache_type, 'q8_0/q4_0');
      assert.equal(res.saved.inkling_bnl_adaptive_gate, true);
      assert.equal(res.saved.inkling_bnl_nucleus_p, 0.96);
    } finally {
      delete process.env.DATA_DIR;
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });
});

describe('NexusManager UI backend subprocess', () => {
  it('starts engine.runtime serve, answers cold/warm queries, exposes compiled items, and stops cleanly', async () => {
    const { NexusManager } = require('../interface/server/nexus');
    const repoRoot = path.resolve(__dirname, '..');
    const py = path.join(repoRoot, '.venv', process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python');
    const pythonPath = fs.existsSync(py) ? py : 'python3';
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'localai-nexus-mgr-'));
    fs.writeFileSync(
      path.join(tmp, 'demo_spec.md'),
      '# DemoSpec\n\nDemoSpec describes the test bus.\n\n- **Magic Port**: 4321\n- Error E901: Bus stalled — reset the bus.\n',
      'utf8'
    );
    const freePort = await new Promise((resolve, reject) => {
      const s = http.createServer();
      s.listen(0, '127.0.0.1', () => {
        const p = s.address().port;
        s.close(() => resolve(p));
      });
      s.on('error', reject);
    });
    const mgr = new NexusManager();
    try {
      const info = await mgr.ensureRunning({ pythonPath, workdir: tmp, repoRoot, port: freePort, tinyCoreUrl: '' });
      assert.equal(info.running, true);
      assert.equal(info.port, freePort);

      const cold = await mgr.request('POST', '/v1/chat/completions', {
        model: 'nexus-core',
        messages: [{ role: 'user', content: 'How do I fix DemoSpec error E901?' }],
      });
      assert.ok(cold.choices[0].message.content.includes('E901'));
      assert.equal(cold.nexus_meta.was_cold, true);

      const warm = await mgr.request('POST', '/v1/chat/completions', {
        model: 'nexus-core',
        messages: [{ role: 'user', content: 'What is the DemoSpec Magic Port?' }],
      });
      assert.ok(warm.choices[0].message.content.includes('4321'));
      assert.equal(warm.nexus_meta.was_cold, false);

      const comp = await mgr.request('GET', '/v1/nexus/compiled');
      assert.ok(comp.facts.length >= 1 && comp.edges.length >= 1);
    } finally {
      await mgr.stop();
      assert.equal(mgr.running, false);
      fs.rmSync(tmp, { recursive: true, force: true });
    }
  });
});

