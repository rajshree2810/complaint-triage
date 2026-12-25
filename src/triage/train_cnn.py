"""Multi-task text CNN (PyTorch, trained from scratch): product category + dispute risk."""
from __future__ import annotations

import json
import re
import time
from collections import Counter

import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from . import config as C
from .evaluate import dispute_metrics, ms_per_doc, per_class_report, product_metrics, save_json
from .train_baseline import load_splits

TOKEN = re.compile(r"[a-z']+")
MAXLEN, VOCAB_MAX, EMB, FILTERS = 300, 30_000, 128, 128
PAD, UNK = 0, 1


def tokenize(t: str):
    return TOKEN.findall(t)


def build_vocab(texts, max_size=VOCAB_MAX, min_freq=3):
    cnt = Counter(w for t in texts for w in tokenize(t))
    words = [w for w, c in cnt.most_common(max_size - 2) if c >= min_freq]
    return {w: i + 2 for i, w in enumerate(words)}


def encode(texts, vocab, maxlen=MAXLEN):
    out = np.zeros((len(texts), maxlen), dtype=np.int64)
    for i, t in enumerate(texts):
        ids = [vocab.get(w, UNK) for w in tokenize(t)][:maxlen]
        out[i, : len(ids)] = ids
    return torch.from_numpy(out)


class TextCNN(nn.Module):
    def __init__(self, vocab_size, n_classes, emb=EMB, filters=FILTERS, kernels=(3, 4, 5), drop=0.4):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=PAD)
        self.convs = nn.ModuleList([nn.Conv1d(emb, filters, k) for k in kernels])
        self.drop = nn.Dropout(drop)
        h = filters * len(kernels)
        self.product = nn.Linear(h, n_classes)
        self.dispute = nn.Linear(h, 1)

    def forward(self, x):
        e = self.emb(x).transpose(1, 2)
        h = torch.cat([torch.relu(c(e)).max(dim=2).values for c in self.convs], dim=1)
        h = self.drop(h)
        return self.product(h), self.dispute(h).squeeze(1)


@torch.no_grad()
def predict(model, X, bs=512):
    model.eval()
    lp, ld = [], []
    for i in range(0, len(X), bs):
        a, b = model(X[i : i + bs])
        lp.append(torch.softmax(a, 1)); ld.append(torch.sigmoid(b))
    return torch.cat(lp).numpy(), torch.cat(ld).numpy()


def main(epochs=8):
    torch.manual_seed(C.SEED); np.random.seed(C.SEED)
    tr, va, te = load_splits()
    classes = sorted(tr["product"].unique())
    cidx = {c: i for i, c in enumerate(classes)}
    vocab = build_vocab(tr.text)
    Xtr, Xva, Xte = (encode(d.text.tolist(), vocab) for d in (tr, va, te))
    ytr = torch.tensor(tr["product"].map(cidx).values); dtr = torch.tensor(tr.disputed.values, dtype=torch.float32)

    counts = np.bincount(ytr.numpy(), minlength=len(classes))
    w = torch.tensor((counts.sum() / (len(classes) * counts)) ** 0.5, dtype=torch.float32)  # softened class weights
    model = TextCNN(len(vocab) + 2, len(classes))
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    ce, bce = nn.CrossEntropyLoss(weight=w), nn.BCEWithLogitsLoss(pos_weight=torch.tensor(2.0))

    mlflow.set_tracking_uri(f"sqlite:///{C.ROOT / 'mlflow.db'}"); mlflow.set_experiment("complaint-triage")
    best, best_state, bs = -1, None, 128
    with mlflow.start_run(run_name="text_cnn"):
        mlflow.log_params({"maxlen": MAXLEN, "vocab": len(vocab), "emb": EMB, "filters": FILTERS, "epochs": epochs})
        for ep in range(1, epochs + 1):
            model.train(); t0 = time.time(); perm = torch.randperm(len(Xtr)); tot = 0
            for i in range(0, len(perm), bs):
                idx = perm[i : i + bs]
                a, b = model(Xtr[idx])
                loss = ce(a, ytr[idx]) + 0.5 * bce(b, dtr[idx])
                opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(idx)
            pp, pd_ = predict(model, Xva)
            f1 = f1_score(va["product"].map(cidx), pp.argmax(1), average="macro")
            pr = dispute_metrics(va.disputed, pd_)["pr_auc"]
            print(f"epoch {ep}: loss {tot/len(perm):.4f}  val macro-F1 {f1:.4f}  val dispute PR-AUC {pr:.4f}  ({time.time()-t0:.0f}s)", flush=True)
            mlflow.log_metrics({"val_macro_f1": f1, "val_dispute_pr_auc": pr}, step=ep)
            if f1 > best:
                best, best_state = f1, {k: v.clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best_state)

        pp, pd_ = predict(model, Xte)
        pred = [classes[i] for i in pp.argmax(1)]
        res = {
            "model": "text_cnn",
            "product": product_metrics(te["product"], pred),
            "dispute": dispute_metrics(te.disputed, pd_),
            "ms_per_doc": ms_per_doc(lambda t: predict(model, encode(t, vocab)), te.text.tolist()[:500]),
            "best_val_macro_f1": best, "n_params": sum(p.numel() for p in model.parameters()),
            "per_class": per_class_report(te["product"], pred),
        }
        print({k: res[k] for k in ("product", "dispute", "ms_per_doc", "n_params")})
        mlflow.log_metrics({f"test_{k}": v for k, v in res["product"].items()})
        mlflow.log_metrics({f"test_dispute_{k}": v for k, v in res["dispute"].items()})
        mlflow.log_metric("ms_per_doc", res["ms_per_doc"])

    torch.save({"state": best_state, "classes": classes, "vocab_size": len(vocab) + 2}, C.MODELS_DIR / "text_cnn.pt")
    (C.MODELS_DIR / "cnn_vocab.json").write_text(json.dumps(vocab))
    save_json(res, C.REPORTS_DIR / "metrics_text_cnn.json")


if __name__ == "__main__":
    main()
