"""Save reference statistics from the training/validation data, used for drift monitoring and risk bands."""
from __future__ import annotations

import json

import numpy as np

from . import config as C
from .inference import Triager
from .train_baseline import load_splits

WORD_BINS = [0, 25, 50, 100, 150, 250, 400, 10_000]


def main():
    tr, va, _ = load_splits()
    t = Triager()
    scores = t.disp.predict_proba(t.vec.transform(va.text))[:, 1]
    ref = {
        "product_dist": tr["product"].value_counts(normalize=True).round(6).to_dict(),
        "word_bins": WORD_BINS,
        "word_dist": (np.histogram(tr.n_words, bins=WORD_BINS)[0] / len(tr)).round(6).tolist(),
        "dispute_val_scores": np.round(np.sort(scores), 5).tolist()[:: max(1, len(scores) // 500)],
        "train_period": [str(tr.date.min())[:10], str(tr.date.max())[:10]],
    }
    (C.MODELS_DIR / "reference.json").write_text(json.dumps(ref))
    print("reference saved:", {k: (v if k != "dispute_val_scores" else f"{len(v)} values") for k, v in ref.items()})


if __name__ == "__main__":
    main()
