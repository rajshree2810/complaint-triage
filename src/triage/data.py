"""Load, clean and split the CFPB complaints (time-based split, no leakage)."""
from __future__ import annotations

import re

import pandas as pd

from . import config as C

_REDACTED = re.compile(r"\bx{2,}\b", flags=re.IGNORECASE)  # CFPB masks personal data as XXXX
_MONEY = re.compile(r"\{?\$\s?[\d,\.]+\}?")
_NUMBER = re.compile(r"\b\d[\d,\.]*\b")
_SPACES = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Lower-case and normalise redactions, money and numbers so the model sees patterns, not noise."""
    t = str(text).lower()
    t = _REDACTED.sub(" redacted ", t)
    t = _MONEY.sub(" money ", t)
    t = _NUMBER.sub(" num ", t)
    return _SPACES.sub(" ", t).strip()


def load_raw(path=C.RAW_CSV) -> pd.DataFrame:
    return pd.read_csv(path, low_memory=False)


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Keep complaints that have a narrative, drop near-empty and duplicate texts, add label columns."""
    d = df[df[C.TEXT_COL].notna()].copy()
    d["date"] = pd.to_datetime(d[C.DATE_COL], errors="coerce")
    d = d.dropna(subset=["date", C.PRODUCT_COL])
    d["n_words"] = d[C.TEXT_COL].str.split().str.len()
    d = d[d["n_words"] >= C.MIN_WORDS]
    d = d.sort_values("date").drop_duplicates(subset=C.TEXT_COL, keep="first")  # earliest copy wins
    d["text"] = d[C.TEXT_COL].map(clean_text)
    d["product"] = d[C.PRODUCT_COL].astype(str)
    d["disputed"] = (d[C.DISPUTE_COL].astype(str).str.lower() == "yes").astype(int)
    keep = [C.ID_COL, "date", "product", "disputed", "text", "n_words", C.TEXT_COL, "company", "submitted_via"]
    return d[keep].rename(columns={C.TEXT_COL: "raw_text"}).reset_index(drop=True)


def time_split(d: pd.DataFrame, train_frac=C.TRAIN_FRAC, val_frac=C.VAL_FRAC):
    """Split by whole dates: oldest ~70% train, next ~15% validation, newest ~15% test.

    Cutoffs are dates, so no calendar day appears in two splits.
    """
    d = d.sort_values("date").reset_index(drop=True)
    cut1 = d["date"].iloc[int(len(d) * train_frac)].normalize()
    cut2 = d["date"].iloc[int(len(d) * (train_frac + val_frac))].normalize()
    train = d[d["date"] < cut1].copy()
    val = d[(d["date"] >= cut1) & (d["date"] < cut2)].copy()
    test = d[d["date"] >= cut2].copy()
    return train, val, test


def build_splits(path=C.RAW_CSV):
    d = prepare(load_raw(path))
    return time_split(d)


if __name__ == "__main__":
    tr, va, te = build_splits()
    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", tr), ("val", va), ("test", te)):
        part.to_csv(C.PROCESSED_DIR / f"{name}.csv.gz", index=False)
        print(f"{name}: {len(part):6d} rows  {part.date.min().date()} -> {part.date.max().date()}  "
              f"disputed rate {part.disputed.mean():.3f}")
