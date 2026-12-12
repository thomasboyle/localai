'use strict';
const path = require('path');
const fs = require('fs');

const ROOT = path.resolve(__dirname, '..');
const REPO_ROOT = path.resolve(ROOT, '..');
const KERNELS_DIR = path.join(REPO_ROOT, 'kernels');
const DATA = process.env.DATA_DIR
  ? path.resolve(process.env.DATA_DIR)
  : path.join(ROOT, 'data');
const CHATS_DIR = path.join(DATA, 'chats');
const SETTINGS_PATH = path.join(DATA, 'settings.json');
const PUBLIC = path.join(ROOT, 'public');
const IS_REAL_DATA = path.resolve(DATA) === path.resolve(path.join(ROOT, 'data'));

function ensureDirs() {
  fs.mkdirSync(CHATS_DIR, { recursive: true });
  fs.mkdirSync(DATA, { recursive: true });
}

module.exports = { ROOT, REPO_ROOT, KERNELS_DIR, DATA, CHATS_DIR, SETTINGS_PATH, PUBLIC, IS_REAL_DATA, ensureDirs };
