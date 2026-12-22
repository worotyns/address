// Pure-JS runtime for the tiny CRF tagger: embeddings → ReLU MLP → BIO-constrained CRF Viterbi.
// Reads weights.bin (float16 tables + float32 head/CRF) + model.json layout exported by scripts/export_js.py.

function decodeFloat16(view, offset, count) {
  const out = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    const h = view.getUint16(offset + i * 2, true);
    const sign = h & 0x8000 ? -1 : 1;
    const exp = (h >> 10) & 0x1F;
    const mant = h & 0x3FF;
    let val;
    if (exp === 0) val = mant * 2 ** -24;
    else if (exp === 31) val = mant ? NaN : Infinity;
    else val = (1 + mant / 1024) * 2 ** (exp - 15);
    out[i] = sign * val;
  }
  return out;
}

function readFloat32(view, offset, count) {
  const out = new Float32Array(count);
  for (let i = 0; i < count; i++) out[i] = view.getFloat32(offset + i * 4, true);
  return out;
}

export class TinyModel {
  constructor(modelJson, weightsBuffer) {
    this.labels = modelJson.labels;
    this.numLabels = this.labels.length;
    this.hidden = modelJson.hidden;
    this.buckets = modelJson.buckets;
    this.dims = modelJson.dims;
    this.inDim = this.dims.word + this.dims.char + this.dims.ctx + this.dims.feat;
    const view = new DataView(weightsBuffer);
    const arr = (name) => {
      const l = modelJson.layout[name];
      const count = l.shape.reduce((a, b) => a * b, 1);
      return l.dtype === 'f16' ? decodeFloat16(view, l.offset, count) : readFloat32(view, l.offset, count);
    };
    this.wordEmb = arr('word.emb'); // [(W+1)*dw]
    this.charEmb = arr('char.emb');
    this.ctxEmb = arr('ctx.emb');
    this.featEmb = arr('feat.emb');
    this.w1 = arr('w1'); // [inDim, H]
    this.w2 = arr('w2'); // [H, L]
    this.b1 = arr('b1'); // [H]
    this.b2 = arr('b2'); // [L]
    this.trans = arr('trans'); // [L, L]
    this.start = arr('start'); // [L]
    this.end = arr('end'); // [L]
  }

  emissions(feats) {
    const n = feats.word.length;
    const { word: dw, char: dc, ctx: dx, feat: df } = this.dims;
    const inDim = this.inDim;
    const H = this.hidden;
    const L = this.numLabels;
    const logits = new Float32Array(n * L);
    const x = new Float32Array(inDim);

    for (let t = 0; t < n; t++) {
      x.fill(0);
      // word embedding
      const wBase = feats.word[t] * dw;
      for (let k = 0; k < dw; k++) x[k] = this.wordEmb[wBase + k];
      // char n-grams (mean)
      const cIds = feats.char[t];
      const count = cIds.length || 1;
      for (let k = 0; k < cIds.length; k++) {
        const base = cIds[k] * dc;
        for (let d = 0; d < dc; d++) x[dw + d] += this.charEmb[base + d];
      }
      if (cIds.length > 1) {
        const inv = 1 / count;
        for (let d = 0; d < dc; d++) x[dw + d] *= inv;
      }
      // context bag (sum)
      const xIds = feats.ctx[t];
      for (let k = 0; k < xIds.length; k++) {
        const base = xIds[k] * dx;
        for (let d = 0; d < dx; d++) x[dw + dc + d] += this.ctxEmb[base + d];
      }
      // categorical features bag (sum)
      const fIds = feats.feat[t];
      for (let k = 0; k < fIds.length; k++) {
        const base = fIds[k] * df;
        for (let d = 0; d < df; d++) x[dw + dc + dx + d] += this.featEmb[base + d];
      }
      // hidden = ReLU(x @ w1 + b1)
      const h = new Float32Array(H);
      for (let j = 0; j < H; j++) {
        let s = this.b1[j];
        for (let k = 0; k < inDim; k++) s += x[k] * this.w1[k * H + j];
        h[j] = s > 0 ? s : 0;
      }
      // logits = h @ w2 + b2
      const lBase = t * L;
      for (let j = 0; j < L; j++) {
        let s = this.b2[j];
        for (let k = 0; k < H; k++) s += h[k] * this.w2[k * L + j];
        logits[lBase + j] = s;
      }
    }
    return logits;
  }

  viterbi(logits) {
    const T = logits.length / this.numLabels;
    const L = this.numLabels;
    if (!T) return [];
    const one = 1;
    const scores = new Float64Array(L);
    const next = new Float64Array(L);
    const cols = new Int32Array(L);
    for (let i = 0; i < L; i++) cols[i] = i;
    for (let j = 0; j < L; j++) scores[j] = this.start[j] + logits[j];
    const back = new Int8Array(T * L);
    for (let t = one; t < T; t++) {
      const off = t * L;
      for (let j = 0; j < L; j++) {
        let best = -1e30;
        let bestPrev = 0;
        for (let i = 0; i < L; i++) {
          const cand = scores[i] + this.trans[i * L + j];
          if (cand > best) { best = cand; bestPrev = i; }
        }
        next[j] = best + logits[off + j];
        back[off + j] = bestPrev;
      }
      scores.set(next);
    }
    let bestLast = 0;
    let bestScore = -1e30;
    for (let j = 0; j < L; j++) {
      const s = scores[j] + this.end[j];
      if (s > bestScore) { bestScore = s; bestLast = j; }
    }
    const out = new Array(T);
    let cur = bestLast;
    for (let t = T - 1; t >= 0; t--) {
      out[t] = cur;
      if (t > 0) cur = back[t * L + cur];
    }
    return out;
  }

  // Returns [{type,start,end,text}] from hashed features + token offsets.
  predictSpansFromFeatures(text, feats, tokens) {
    const logits = this.emissions(feats);
    const ids = this.viterbi(logits);
    const spans = [];
    let cur = null;
    for (let i = 0; i < tokens.length; i++) {
      const lab = this.labels[ids[i]];
      if (lab === 'O') {
        if (cur) { spans.push(cur); cur = null; }
        continue;
      }
      const prefix = lab.slice(0, 1);
      const ent = lab.slice(2);
      if (prefix === 'B' || !cur || cur.type !== ent) {
        if (cur) spans.push(cur);
        cur = { type: ent, start: tokens[i].start, end: tokens[i].end };
      } else {
        cur.end = tokens[i].end;
      }
    }
    if (cur) spans.push(cur);
    for (const sp of spans) sp.text = text.slice(sp.start, sp.end).trim();
    return spans;
  }
}
