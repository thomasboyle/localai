'use strict';

/**
 * Build the live <datetime> block handed to the agent harness each request.
 * Always Europe/London wall clock so agents never rely on a stale date.
 */
function formatNowLondon(d = new Date()) {
  const parts = new Intl.DateTimeFormat('en-GB', {
    timeZone: 'Europe/London',
    weekday: 'long',
    year: 'numeric',
    month: 'long',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
    hour12: false,
    timeZoneName: 'short',
  }).formatToParts(d);
  const get = (t) => (parts.find((p) => p.type === t) || {}).value || '';
  const weekday = get('weekday');
  const day = get('day');
  const month = get('month');
  const year = get('year');
  const hour = get('hour');
  const minute = get('minute');
  const second = get('second');
  const tzName = get('timeZoneName') || 'GMT';
  // Also emit ISO-like local stamp for unambiguous parsing.
  const iso = new Intl.DateTimeFormat('en-CA', {
    timeZone: 'Europe/London',
    year: 'numeric',
    month: '2-digit',
    day: '2-digit',
  }).format(d);
  const time = `${hour}:${minute}:${second}`;
  return {
    human: `${weekday} ${day} ${month} ${year}, ${time} (${tzName}, Europe/London)`,
    isoLocal: `${iso} ${time} Europe/London`,
  };
}

function buildDatetimeBlock(d = new Date()) {
  const { human, isoLocal } = formatNowLondon(d);
  return (
    `<datetime>\n` +
    `Current date and time (always live at request start): ${human}\n` +
    `Stamp: ${isoLocal}\n` +
    `Use this for "today", "now", schedules, and recency. Do not invent an older date.\n` +
    `</datetime>`
  );
}

module.exports = {
  formatNowLondon,
  buildDatetimeBlock,
};
