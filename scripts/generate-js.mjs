#!/usr/bin/env node
// npm run generate-js
// Exports the Python-trained tiny model + lexicons to web/js/generated/ for the pure-JS runtime.
// Tries $PYTHON, .venv/bin/python, python3, python (needs numpy to read tiny.npz).

import { spawnSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const script = path.join(ROOT, 'scripts', 'export_js.py');

const candidates = [];
if (process.env.PYTHON) candidates.push(process.env.PYTHON);
const venvPy = process.platform === 'win32'
  ? path.join(ROOT, '.venv', 'Scripts', 'python.exe')
  : path.join(ROOT, '.venv', 'bin', 'python');
if (existsSync(venvPy)) candidates.push(venvPy);
candidates.push('python3', 'python');

for (const cmd of candidates) {
  const res = spawnSync(cmd, [script], { cwd: ROOT, stdio: 'inherit' });
  if (res.error && res.error.code === 'ENOENT') continue;
  process.exit(res.status ?? 1);
}

console.error('generate-js: no Python interpreter found (tried $PYTHON, .venv/bin/python, python3, python).');
console.error('Install deps first: pip install -e ".[train]"');
process.exit(1);
