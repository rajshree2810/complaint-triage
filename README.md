# Consumer Complaint Triage — an end-to-end ML service

![CI](https://github.com/rajshree2810/complaint-triage/actions/workflows/ci.yml/badge.svg)

Routes a consumer financial complaint to the right product team and estimates the risk that the consumer will dispute the
company's response. The repository covers the full path: **data cleaning → time-based evaluation → model comparison →
experiment tracking → REST API → web UI → tests → CI → Docker → drift monitoring.**

> **Live demo:** _add your Hugging Face Space link here after deploying (setup steps in `DEPLOY.md`)_

## Results (held-out test set: the newest 15% of complaints)

| Model | Accuracy | Macro F1 | Dispute PR-AUC | ms / complaint (CPU) |
|---|---|---|---|---|
| **TF-IDF + logistic regression (served)** | **0.853** | **0.716** | **0.313** | **0.19** |
| Text CNN, trained from scratch (PyTorch, 2.4M params) | 0.821 | 0.687 | 0.289 | 0.84 |
| DistilBERT fine-tune (GPU) | _run `notebooks/colab_distilbert_finetune.ipynb`_ | | | |
| LLM zero-shot (500-complaint sample) | _run `notebooks/colab_llm_zeroshot.ipynb`_ | | | |

Dispute base rate is 0.221, so a PR-AUC of 0.313 is a modest lift (ROC-AUC 0.626), not a strong predictor.

**What I learned from the comparison**
1. The simple linear model beat the neural network on both tasks and ran about 4× faster per complaint. Both models were tuned
   only on the validation set; the test set was scored once.
2. Accuracy (85%) looks better than macro F1 (0.72) because the 11 categories are imbalanced. The errors concentrate in tiny
   categories ("Other financial service" has 15 test complaints, "Payday loan" 78) — see `reports/confusion_matrix.png` and
   `reports/per_class_f1.csv`.
3. Predicting dispute risk from text alone is hard. I report it with its base rate instead of accuracy, which would be misleading.

_The DistilBERT and LLM rows are left blank on purpose: they need a GPU and an API key, so they must be run by whoever owns the
repo. The notebooks write `reports/metrics_*.json` and the app's comparison table picks the files up automatically._

## Why the evaluation is trustworthy
- **Time-based split.** Train on 2015-03 → 2015-11, validate on 2015-11 → 2016-01, test on 2016-01 → 2016-04, cut on whole dates.
  Random splitting would let the model see future complaints.
- **Duplicates removed** before splitting, so identical texts cannot appear in both train and test (tested in `tests/test_data.py`).
- **Test set used once**, after all tuning on validation data.
- **Regression guard.** `tests/test_inference.py` fails if accuracy on a held-out sample drops below 75%.

## Architecture

```
CFPB complaints (Kaggle CSV)
   └─ src/triage/data.py        clean, dedupe, time split
        ├─ train_baseline.py    TF-IDF + logistic regression  → models/*.joblib   (MLflow logs)
        ├─ train_cnn.py         multi-task text CNN (PyTorch)  → models/text_cnn.pt (MLflow logs)
        └─ build_reference.py   reference stats for monitoring and risk bands
   inference.py  ── api.py (FastAPI: /predict /health /monitor)
                 └─ app/streamlit_app.py (UI: triage · model card · monitoring)
   monitor.py    PSI drift on text length and product mix, from logged predictions
```

## Three ways to run it
| Version | Where | Notes |
|---|---|---|
| **Browser demo** | `docs/` → GitHub Pages | The same model exported to JSON and scored in JavaScript. Parity-tested against Python on 150 held-out complaints (CI step `node tests/web_parity.js`). Text never leaves the browser. |
| **REST API** | `src/triage/api.py` | FastAPI with validation, health check and drift endpoint. |
| **Streamlit app** | `app/streamlit_app.py` + `Dockerfile` | Triage, model card and monitoring tabs. |

## Quick start

```bash
pip install -r requirements-dev.txt

# 1) data: download "US Consumer Finance Complaints" from Kaggle and put consumer_complaints.csv in data/raw/
#    (kagglehub.dataset_download("kaggle/us-consumer-finance-complaints"))
python -m src.triage.data            # cleaned, time-split data
python -m src.triage.train_baseline  # ~2 min on CPU; logs to MLflow (sqlite)
python -m src.triage.train_cnn       # ~20 min on 2 CPU cores
python -m src.triage.build_reference
python -m src.triage.report          # figures
python -m src.triage.export_web      # refresh docs/model.json for the browser demo
node tests/web_parity.js             # check JS and Python models agree

pytest -q                            # 16 tests
uvicorn src.triage.api:app --port 8000          # REST API  → http://localhost:8000/docs
streamlit run app/streamlit_app.py              # UI       → http://localhost:8501
mlflow ui --backend-store-uri sqlite:///mlflow.db   # compare experiment runs
```

The trained baseline models are committed in `models/`, so the API, UI and tests run without retraining.

**API example**
```bash
curl -X POST localhost:8000/predict -H 'content-type: application/json' \
  -d '{"text": "The servicer keeps losing my mortgage modification paperwork and is threatening foreclosure."}'
```
Returns the product, confidence, top-3 categories, the words that drove the prediction, a dispute-risk band and latency.

## Monitoring
Every prediction is logged (hash, length, predicted class, confidence, latency — never the complaint text). `GET /monitor`
and the UI's Monitoring tab compare the live text-length and product-mix distributions with the training data using the
Population Stability Index (< 0.10 ok, 0.10–0.25 warning, > 0.25 alert). Drift is reported only after 100 logged predictions.

## Docker and CI
`Dockerfile` serves the Streamlit UI on port 7860 (the Hugging Face Spaces convention). The GitHub Actions workflow in
`.github/workflows/ci.yml` runs the tests and builds the image on every push.
The CI run passes: 16 tests and a successful Docker image build on every push.

## Limitations
- Data is from 2015–2016; category names and language have changed since. This is a demonstration, not a production system.
- The "consumer disputed" label no longer appears in newer CFPB exports, so the dispute model cannot be refreshed with new data.
- The live demo runs on a free CPU tier and its prediction logs are not persistent across restarts.

## Possible next steps
Add calibrated probabilities, test a sentence-embedding model, add an active-learning review queue for low-confidence
complaints, and persist monitoring logs in a database.

Data: CFPB Consumer Complaint Database (public domain). Personal data in the text is masked by the CFPB.
