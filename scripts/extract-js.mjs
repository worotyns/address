#!/usr/bin/env node
// Pure-JS CLI: node scripts/extract-js.mjs "Jan Kowalski, ul. Polna 5, 31-001 Kraków, tel. 601 234 567"
// Reads generated assets from web/js/generated/ (create them with `npm run generate-js`).

import { readFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import { createExtractor } from '../web/js/index.js';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const GEN = path.join(ROOT, 'web', 'js', 'generated');

export async function loadNodeExtractor(genDir = GEN) {
  const [modelJson, lexicon] = await Promise.all([
    readFile(path.join(genDir, 'model.json'), 'utf8').then(JSON.parse),
    readFile(path.join(genDir, 'lexicon.json'), 'utf8').then(JSON.parse),
  ]);
  const buf = await readFile(path.join(genDir, 'weights.bin'));
  const weightsBuffer = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
  return createExtractor({ modelJson, lexicon, weightsBuffer });
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const text = process.argv.slice(2).join(' ') || 'Jan Kowalski\nul. Polna 5 m. 2\n31-001 Kraków\ntel. 601 234 567';
  const extractor = await loadNodeExtractor();
  const t0 = performance.now();
  const records = extractor.extractRecords(text);
  const ms = (performance.now() - t0).toFixed(1);
  console.log(JSON.stringify({ records, ms: Number(ms) }, null, 2));
}
