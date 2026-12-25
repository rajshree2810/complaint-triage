// In-browser version of the served model (TF-IDF + logistic regression). Same cleaning and scoring as src/triage.
(function (root) {
  "use strict";

  function cleanText(text) {
    let t = String(text).toLowerCase();
    t = t.replace(/\bx{2,}\b/gi, " redacted ");
    t = t.replace(/\{?\$\s?[\d,.]+\}?/g, " money ");
    t = t.replace(/\b\d[\d,.]*\b/g, " num ");
    return t.replace(/\s+/g, " ").trim();
  }

  function loadModel(raw) {
    const vocabList = raw.vocab.split("\n");
    const index = new Map();
    vocabList.forEach((term, i) => index.set(term, i));
    return Object.assign({}, raw, { vocabList, index });
  }

  // sparse TF-IDF vector: Map(featureIndex -> weight), sublinear tf, L2 normalised (as scikit-learn does)
  function vectorize(m, cleaned) {
    const tokens = cleaned.match(/\b\w\w+\b/g) || [];
    const counts = new Map();
    const add = (term) => {
      const i = m.index.get(term);
      if (i !== undefined) counts.set(i, (counts.get(i) || 0) + 1);
    };
    for (let k = 0; k < tokens.length; k++) {
      add(tokens[k]);
      if (k + 1 < tokens.length) add(tokens[k] + " " + tokens[k + 1]);
    }
    const x = new Map();
    let norm = 0;
    counts.forEach((c, i) => { const w = (1 + Math.log(c)) * m.idf[i]; x.set(i, w); norm += w * w; });
    norm = Math.sqrt(norm) || 1;
    x.forEach((w, i) => x.set(i, w / norm));
    return x;
  }

  function predict(m, text) {
    const t0 = (typeof performance !== "undefined" ? performance : Date).now();
    const x = vectorize(m, cleanText(text));
    const K = m.classes.length;
    const logits = new Array(K).fill(0);
    for (let c = 0; c < K; c++) {
      let s = m.intercept[c];
      x.forEach((w, i) => { s += w * m.coef[c][i] / m.scale; });
      logits[c] = s;
    }
    const mx = Math.max(...logits);
    const exps = logits.map((v) => Math.exp(v - mx));
    const z = exps.reduce((a, b) => a + b, 0);
    const probs = exps.map((v) => v / z);
    const order = probs.map((p, i) => i).sort((a, b) => probs[b] - probs[a]);
    const best = order[0];

    let d = m.dispute_intercept;
    x.forEach((w, i) => { d += w * m.dispute_coef[i] / m.scale; });
    const dispute = 1 / (1 + Math.exp(-d));
    const ref = m.dispute_ref;
    const pct = ref.filter((v) => v <= dispute).length / ref.length;
    const band = pct >= 0.8 ? "high" : pct >= 0.5 ? "medium" : "low";

    const contrib = [];
    x.forEach((w, i) => contrib.push([i, w * m.coef[best][i] / m.scale]));
    contrib.sort((a, b) => b[1] - a[1]);
    const keyTerms = contrib.slice(0, 5).filter((c) => c[1] > 0).map((c) => m.vocabList[c[0]]);
    const now = (typeof performance !== "undefined" ? performance : Date).now();
    return {
      product: m.classes[best], confidence: probs[best],
      top: order.slice(0, 3).map((i) => ({ product: m.classes[i], prob: probs[i] })),
      keyTerms, disputeScore: dispute, disputePercentile: pct, disputeRisk: band,
      nWords: String(text).split(/\s+/).filter(Boolean).length, latencyMs: now - t0,
    };
  }

  const api = { cleanText, loadModel, vectorize, predict };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.Triage = api;
})(typeof self !== "undefined" ? self : this);
