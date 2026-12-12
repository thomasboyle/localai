'use strict';
/**
 * Thinking levels -> llama.cpp reasoning token budget.
 * Budget is the number of tokens the model may spend inside its thinking block;
 * -1 means unrestricted.
 */
const THINKING = {
  levels: { low: 512, medium: 1024, high: 2048, ultra: -1 },
  default_level: 'medium',
};

function normalizeLevel(level) {
  const key = String(level || '').toLowerCase();
  return THINKING.levels[key] != null ? key : THINKING.default_level;
}

function budgetFor(level) {
  return THINKING.levels[normalizeLevel(level)];
}

/**
 * Translate the UI's thinking_level into llama-server reasoning params.
 * Returns the budget, or null when the caller sent no level (payload untouched).
 * The UI-only `thinking_level` field is always removed from the payload.
 *
 * Also forces reasoning_format=deepseek so channel/<think> traces are extracted
 * into message.reasoning_content for every thinking model (Qwen3, Gemma4, …).
 */
function applyThinkingParams(payload, level) {
  const hasLevel = level != null && String(level) !== '';
  delete payload.thinking_level;
  if (!hasLevel) return null;
  const budget = budgetFor(level);
  payload.chat_template_kwargs = { ...(payload.chat_template_kwargs || {}), enable_thinking: true };
  payload.reasoning_budget_tokens = budget;
  // Prefer deepseek extraction whenever the UI asked for thinking. Callers that
  // already set reasoning_format keep their choice.
  if (payload.reasoning_format == null || payload.reasoning_format === '') {
    payload.reasoning_format = 'deepseek';
  }
  return budget;
}

module.exports = { THINKING, normalizeLevel, budgetFor, applyThinkingParams };
