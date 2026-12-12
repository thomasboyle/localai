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
const { DEFAULTS } = require('../interface/server/settings');
const { AgentBridge } = require('../interface/server/agentBridge');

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
});

describe('llama launch environment & args', () => {
  it('unsets GGML_CUDA_DISABLE_GRAPHS/FUSION instead of setting "0" and preserves Windows Path', () => {
    const baseEnv = {
      Path: 'C:\\Windows\\System32;C:\\Custom\\CUDA\\bin',
      GGML_CUDA_DISABLE_GRAPHS: '1',
      ggml_cuda_disable_fusion: '1',
    };
    const env = llama.buildChildEnv(baseEnv, 'D:\\LocalAI\\llama.cpp\\build-cuda-inkling2\\bin', {
      isInkling: true,
      platform: 'win32',
      cudaDirs: ['C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.8\\bin'],
    });

    assert.equal('GGML_CUDA_DISABLE_GRAPHS' in env, false);
    assert.equal('GGML_CUDA_DISABLE_FUSION' in env, false);
    assert.equal('ggml_cuda_disable_fusion' in env, false);
    assert.equal('PATH' in env, false);
    assert.equal(
      env.Path,
      'D:\\LocalAI\\llama.cpp\\build-cuda-inkling2\\bin;C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.8\\bin;C:\\Windows\\System32;C:\\Custom\\CUDA\\bin'
    );
  });

  it('uses auto-fit for non-Mini Inkling 2 variants and targeted split for Inkling 2 Mini', () => {
    const miniArgs = llama.buildArgs(
      { ...DEFAULTS, extra_args: ['--no-cuda-graph', '--jinja'] },
      '/models/Inkling-2-Mini-UD-Q4_K_M.gguf',
      null,
      { isInkling: true, isInkling2Mini: true, architecture: 'inkling2_loop' }
    );
    assert.equal(miniArgs[miniArgs.indexOf('-ngl') + 1], '99');
    assert.equal(miniArgs[miniArgs.indexOf('-fit') + 1], 'off');
    assert.equal(miniArgs[miniArgs.indexOf('-fa') + 1], 'on');
    assert.equal(miniArgs.includes('--no-cuda-graph'), false);
    assert.equal(miniArgs.includes('--jinja'), true);
    assert.equal(miniArgs[miniArgs.indexOf('-ot') + 1], llama.buildInkling2MiniMoeOt(9));

    const smallArgs = llama.buildArgs(
      { ...DEFAULTS, gpu_layers: 'auto', context_size: 8192 },
      '/models/Inkling-2-Small-UD-Q4_K_M.gguf',
      null,
      { isInkling: true, isInkling2Mini: false, architecture: 'inkling2' }
    );
    assert.equal(smallArgs[smallArgs.indexOf('-ngl') + 1], 'auto');
    assert.equal(smallArgs[smallArgs.indexOf('-fit') + 1], 'on');
    assert.equal(smallArgs[smallArgs.indexOf('-fitc') + 1], '8192');
    assert.equal(smallArgs[smallArgs.indexOf('-fa') + 1], 'on');
  });

  it('builds exact Inkling 2 Mini CPU MoE override regexes for 0..9 GPU core layers', () => {
    assert.equal(
      llama.buildInkling2MiniMoeOt(9),
      'blk\\.([0-5]|1[5-9]|2[0-3])\\.ffn_.*_exps\\.=CPU,token_embd\\.weight=CPU'
    );
    for (let gpuCore = 0; gpuCore <= 9; gpuCore++) {
      const ot = llama.buildInkling2MiniMoeOt(gpuCore);
      const pattern = ot.split(',')[0].split('=')[0];
      const re = new RegExp(pattern);
      for (let layer = 0; layer < 24; layer++) {
        const shouldBeCpu = layer < 6 || layer >= 6 + gpuCore;
        assert.equal(
          re.test(`blk.${layer}.ffn_gate_up_exps.weight`),
          shouldBeCpu,
          `gpuCore=${gpuCore} layer=${layer} pattern=${pattern}`
        );
      }
    }
  });

  it('detects silent CPU fallback and WDDM VRAM overflow from llama-server logs', () => {
    const okRt = llama.createRuntimeState({ freeMib: 7600, totalMib: 8192, name: 'GTX 1080' }, 9);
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
    const okHealth = llama.evaluateRuntimeHealth(okRt, { isInkling: true, isInkling2Mini: true, gpuCoreCount: 9 });
    assert.equal(okHealth.cpuFallback, false);
    assert.equal(okHealth.vramOverflowMib, 0);
    assert.equal(okHealth.recommendedGpuCoreCount, null);
    assert.equal(okHealth.warning, null);

    const spillRt = llama.createRuntimeState({ freeMib: 6800, totalMib: 8192, name: 'GTX 1080' }, 9);
    for (const line of [
      'load_tensors: offloaded 25/25 layers to GPU',
      'load_tensors:        CUDA0 model buffer size =  6600.00 MiB',
      'load_tensors:          CPU model buffer size =  7800.00 MiB',
      'llama_kv_cache:      CUDA0 KV buffer size =   450.00 MiB',
      'llama_context:      CUDA0 compute buffer size =   450.00 MiB',
    ]) {
      llama.updateRuntimeFromLogLine(spillRt, line);
    }
    const spillHealth = llama.evaluateRuntimeHealth(spillRt, { isInkling: true, isInkling2Mini: true, gpuCoreCount: 9 });
    assert.equal(spillHealth.cpuFallback, false);
    assert.ok(spillHealth.vramOverflowMib > 0);
    assert.equal(spillHealth.recommendedGpuCoreCount, 7);
    assert.match(spillHealth.warning, /VRAM overflow/i);

    const cpuRt = llama.createRuntimeState({ freeMib: 7600, totalMib: 8192, name: 'GTX 1080' }, 9);
    llama.updateRuntimeFromLogLine(cpuRt, 'load_tensors: offloaded 0/25 layers to GPU');
    llama.updateRuntimeFromLogLine(cpuRt, 'load_tensors: CPU model buffer size = 14000.00 MiB');
    const cpuHealth = llama.evaluateRuntimeHealth(cpuRt, { isInkling: true, isInkling2Mini: true, gpuCoreCount: 9 });
    assert.equal(cpuHealth.cpuFallback, true);
    assert.match(cpuHealth.warning, /0 layers on CUDA/i);
  });
});
