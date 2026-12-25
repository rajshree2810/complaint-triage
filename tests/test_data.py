from src.triage import config as C
from src.triage.data import clean_text, prepare, time_split


def test_clean_text_masks_redactions_money_and_numbers():
    out = clean_text("I paid {$1,200.50} to XXXX on 12/05 and called 3 times")
    assert "xxxx" not in out and "$" not in out
    assert "redacted" in out and "money" in out and "num" in out


def test_prepare_drops_empty_short_and_duplicate_texts(raw_like):
    d = prepare(raw_like)
    assert d["raw_text"].notna().all()
    assert (d["n_words"] >= C.MIN_WORDS).all()
    assert not d["raw_text"].duplicated().any()
    assert not d["complaint_id"].isin([10**9, 10**9 + 1, 10**9 + 2]).any()


def test_labels_are_binary_and_products_present(raw_like):
    d = prepare(raw_like)
    assert set(d["disputed"].unique()) <= {0, 1}
    assert d["product"].nunique() >= 5


def test_time_split_has_no_overlap_and_is_chronological(raw_like):
    tr, va, te = time_split(prepare(raw_like))
    assert len(tr) and len(va) and len(te)
    assert tr["date"].max() < va["date"].min() <= va["date"].max() < te["date"].min()   # strict date order
    ids = [set(x["complaint_id"]) for x in (tr, va, te)]
    assert not (ids[0] & ids[1]) and not (ids[1] & ids[2]) and not (ids[0] & ids[2])
    texts = [set(x["raw_text"]) for x in (tr, va, te)]
    assert not (texts[0] & texts[2]) and not (texts[0] & texts[1])                      # no duplicate text leakage


def test_split_proportions_are_roughly_70_15_15(raw_like):
    tr, va, te = time_split(prepare(raw_like))
    n = len(tr) + len(va) + len(te)
    assert 0.55 < len(tr) / n < 0.85
