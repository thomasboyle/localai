'use strict';

const LONDON_PARTS_FMT = new Intl.DateTimeFormat('en-GB', {
  timeZone: 'Europe/London',
  weekday: 'long',
  year: 'numeric',
  month: 'long',
  day: '2-digit',
  hour: '2-digit',
  minute: '2-digit',
  second: '2-digit',
  hour12: false,
  timeZoneName: 'short',
});

const MONTH_NUM = {
  January: '01',
  February: '02',
  March: '03',
  April: '04',
  May: '05',
  June: '06',
  July: '07',
  August: '08',
  September: '09',
  October: '10',
  November: '11',
  December: '12',
};

/**
 * Build the live <datetime> block handed to the agent harness each request.
 * Always Europe/London wall clock so agents never rely on a stale date.
 */
function formatNowLondon(d = new Date()) {
  const parts = LONDON_PARTS_FMT.formatToParts(d);
  let weekday = '';
  let dayPadded = '';
  let month = '';
  let year = '';
  let hour = '';
  let minute = '';
  let second = '';
  let tzName = '';
  for (let i = 0; i < parts.length; i++) {
    const p = parts[i];
    switch (p.type) {
      case 'weekday': weekday = p.value; break;
      case 'day': dayPadded = p.value; break;
      case 'month': month = p.value; break;
      case 'year': year = p.value; break;
      case 'hour': hour = p.value; break;
      case 'minute': minute = p.value; break;
      case 'second': second = p.value; break;
      case 'timeZoneName': tzName = p.value; break;
    }
  }
  if (!tzName) tzName = 'GMT';
  const day = dayPadded.length === 2 && dayPadded.charCodeAt(0) === 48 ? dayPadded.slice(1) : dayPadded;
  const iso = `${year}-${MONTH_NUM[month] || '01'}-${dayPadded}`;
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
