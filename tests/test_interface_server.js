'use strict';
const { describe, it, beforeEach, afterEach } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');

const compaction = require('../interface/server/compaction');
const reasoning = require('../interface/server/reasoning');
const datetime = require('../interface/server/datetime');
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
