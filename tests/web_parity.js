// Checks that the in-browser JavaScript model gives the same answers as the Python model.
// Run: node tests/web_parity.js
const fs = require("fs");
const path = require("path");
const T = require("../docs/triage.js");

const root = path.join(__dirname, "..");
const model = T.loadModel(JSON.parse(fs.readFileSync(path.join(root, "docs", "model.json"), "utf8")));
const cases = JSON.parse(fs.readFileSync(path.join(__dirname, "fixtures", "web_parity_cases.json"), "utf8"));

let sameClass = 0, maxConfDiff = 0, maxDisputeDiff = 0, sameTerms = 0;
for (const c of cases) {
  const r = T.predict(model, c.text);
  if (r.product === c.product) sameClass++;
  maxConfDiff = Math.max(maxConfDiff, Math.abs(r.confidence - c.confidence));
  maxDisputeDiff = Math.max(maxDisputeDiff, Math.abs(r.disputeScore - c.dispute_score));
  if (r.keyTerms[0] === c.key_terms[0]) sameTerms++;
}
const n = cases.length;
console.log(`cases: ${n}`);
console.log(`same predicted product: ${sameClass}/${n}`);
console.log(`max |confidence diff|: ${maxConfDiff.toFixed(4)}`);
console.log(`max |dispute score diff|: ${maxDisputeDiff.toFixed(4)}`);
console.log(`same top key term: ${sameTerms}/${n}`);

let failed = false;
if (sameClass / n < 0.99) { console.error("FAIL: predicted products differ"); failed = true; }
if (maxConfDiff > 0.02) { console.error("FAIL: confidence differs too much"); failed = true; }
if (maxDisputeDiff > 0.02) { console.error("FAIL: dispute score differs too much"); failed = true; }
process.exit(failed ? 1 : 0);
