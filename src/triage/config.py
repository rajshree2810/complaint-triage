"""Central configuration: paths and constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_CSV = ROOT / "data" / "raw" / "consumer_complaints.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
LOG_PATH = ROOT / "logs" / "predictions.jsonl"

TEXT_COL = "consumer_complaint_narrative"
PRODUCT_COL = "product"
DISPUTE_COL = "consumer_disputed?"
DATE_COL = "date_received"
ID_COL = "complaint_id"

MIN_WORDS = 10
TRAIN_FRAC, VAL_FRAC = 0.70, 0.15  # remaining 15% is the test set (latest dates)
SEED = 42
