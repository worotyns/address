// address-extract — pure JavaScript runtime (no Python, no WASM, no dependencies).
// Model: 2.3 MB hashed-feature CRF tagger exported to web/js/generated/ by `npm run generate-js`.

import { createFeatureExtractor, tokenizeWithOffsets } from './features.js';
import { TinyModel } from './model.js';
import { createPostprocessor } from './postprocess.js';

export function createExtractor({ modelJson, lexicon, weightsBuffer }) {
  const features = createFeatureExtractor(lexicon, modelJson.buckets);
  const model = new TinyModel(modelJson, weightsBuffer);
  const post = createPostprocessor(lexicon);

  function predictWords(text) {
    if (!text || !text.trim()) return [];
    const tokens = tokenizeWithOffsets(text);
    if (!tokens.length) return [];
    const feats = features.extractFeatures(text, tokens);
    const logits = model.emissions(feats);
    return model.viterbi(logits).map((i) => model.labels[i]);
  }

  function predictSpans(text) {
    if (!text || !text.trim()) return [];
    const tokens = tokenizeWithOffsets(text);
    if (!tokens.length) return [];
    const feats = features.extractFeatures(text, tokens);
    return model.predictSpansFromFeatures(text, feats, tokens);
  }

  function extractRecords(text) {
    if (!text || !text.trim()) return [];
    return post.assembleRecords(text, predictSpans(text));
  }

  return { extractRecords, predictSpans, predictWords, tokenizeWithOffsets };
}

export async function loadExtractor(baseUrl = null) {
  const base = baseUrl ?? new URL('./generated/', import.meta.url).toString();
  const [modelJson, lexicon] = await Promise.all([
    fetch(`${base}model.json`).then((r) => { if (!r.ok) throw new Error(`model.json: HTTP ${r.status}`); return r.json(); }),
    fetch(`${base}lexicon.json`).then((r) => { if (!r.ok) throw new Error(`lexicon.json: HTTP ${r.status}`); return r.json(); }),
  ]);
  const weightsRes = await fetch(`${base}weights.bin`);
  if (!weightsRes.ok) throw new Error(`weights.bin: HTTP ${weightsRes.status}`);
  const weightsBuffer = await weightsRes.arrayBuffer();
  return createExtractor({ modelJson, lexicon, weightsBuffer });
}
