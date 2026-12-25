import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def sample() -> pd.DataFrame:
    return pd.read_csv(ROOT / "tests" / "fixtures" / "sample_complaints.csv")


@pytest.fixture(scope="session")
def raw_like(sample) -> pd.DataFrame:
    """Rebuild a frame shaped like the raw CFPB CSV from the fixture (adds duplicates and short rows)."""
    d = pd.DataFrame({
        "complaint_id": sample.complaint_id,
        "date_received": pd.to_datetime(sample.date).dt.strftime("%Y-%m-%d"),
        "product": sample["product"],
        "consumer_complaint_narrative": sample.raw_text,
        "consumer_disputed?": sample.disputed.map({1: "Yes", 0: "No"}),
        "company": "ACME BANK",
        "submitted_via": "Web",
    })
    dup = d.iloc[[0]].copy(); dup["complaint_id"] = 10**9           # exact duplicate text, later id
    short = d.iloc[[1]].copy(); short["consumer_complaint_narrative"] = "too short"; short["complaint_id"] = 10**9 + 1
    empty = d.iloc[[2]].copy(); empty["consumer_complaint_narrative"] = None; empty["complaint_id"] = 10**9 + 2
    return pd.concat([d, dup, short, empty], ignore_index=True)
