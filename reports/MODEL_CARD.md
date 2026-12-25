### Model card

**Task.** Given the text of a consumer financial complaint, (A) predict which of 11 product categories it belongs to, and
(B) estimate the risk that the consumer will dispute the company's response.

**Served model.** TF-IDF (1–2-grams, 100k features) + logistic regression. Chosen because it was the most accurate on the
validation and test sets and the fastest, not because it is simpler.

**Data.** 65,160 public CFPB complaints that include a consumer narrative (March 2015 – April 2016), from the Kaggle copy of the
CFPB Consumer Complaint Database. Personal data in the text is already masked by the CFPB (shown as "XXXX").
After removing very short and duplicate texts: train 45,529 / validation 9,770 / test 9,861, **split by date** so the test set
is the newest period.

**Intended use.** A portfolio demonstration of a triage service: suggest a routing category and flag complaints for human review.
It is not a decision system. Predictions below 50% confidence are marked for human review in the UI.

**Known limitations.**
- The data is from 2015–2016. Product category names have since changed, and complaint language has shifted.
- Small categories ("Other financial service": 15 test complaints, "Payday loan": 78) have low and noisy scores.
- The dispute-risk model is a weak signal: PR-AUC 0.31 against a 0.22 base rate. Use it only to help rank complaints.
- The dispute field is not present in newer CFPB exports, so this task cannot be refreshed with current data.
- The service does not store complaint text; it logs only a short hash, length, prediction and latency for monitoring.
