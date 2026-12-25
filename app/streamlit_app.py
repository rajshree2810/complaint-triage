"""Streamlit UI for the complaint triage service."""
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.triage import config as C  # noqa: E402
from src.triage import monitor  # noqa: E402
from src.triage.inference import Triager, log_prediction  # noqa: E402

st.set_page_config(page_title="Complaint Triage", page_icon="📨", layout="wide")


@st.cache_resource
def load_model():
    return Triager()


@st.cache_data
def load_examples():
    p = ROOT / "tests" / "fixtures" / "sample_complaints.csv"
    return pd.read_csv(p).head(40) if p.exists() else pd.DataFrame()


triager = load_model()
examples = load_examples()
RISK_COLOUR = {"high": "🔴 High", "medium": "🟠 Medium", "low": "🟢 Low"}

st.title("📨 Consumer Complaint Triage")
st.caption("Routes a financial complaint to the right product team and estimates the risk that the consumer "
           "will dispute the company's response. Trained on public CFPB complaints (2015–2016).")

tab_triage, tab_model, tab_monitor = st.tabs(["Triage a complaint", "Model card", "Monitoring"])

with tab_triage:
    left, right = st.columns([3, 2])
    with left:
        if not examples.empty and st.button("Load a random example complaint"):
            st.session_state["text"] = examples.sample(1).iloc[0]["raw_text"]
        text = st.text_area("Complaint text", key="text", height=260,
                            placeholder="Paste a consumer complaint here (at least 20 characters)…")
        run = st.button("Triage", type="primary", disabled=len(text.strip()) < 20)
    if run:
        res = triager.predict(text)
        log_prediction(res, text)
        with right:
            st.metric("Predicted product", res["product"], f"{res['confidence']:.0%} confidence")
            st.metric("Dispute risk", RISK_COLOUR.get(res["dispute_risk"], "n/a"),
                      None if res["dispute_percentile"] is None
                      else f"higher than {res['dispute_percentile']:.0%} of validation complaints", delta_color="off")
            st.write("**Top 3 categories**")
            st.bar_chart(pd.DataFrame(res["top_products"]).set_index("product"), horizontal=True)
            if res["key_terms"]:
                st.write("**Words that pushed the prediction:** " + ", ".join(f"`{t}`" for t in res["key_terms"]))
            st.caption(f"{res['n_words']} words · {res['latency_ms']:.1f} ms")
        if res["confidence"] < 0.5:
            st.warning("Low confidence: a human should check where this complaint is routed.")

with tab_model:
    st.subheader("Results on the held-out test set (newest 15% of complaints)")
    rows, base = [], None
    for f in sorted((ROOT / "reports").glob("metrics_*.json")):
        m = json.loads(f.read_text())
        disp = m.get("dispute") or {}
        base = base or disp.get("base_rate")
        rows.append({"model": m["model"], "accuracy": m["product"]["accuracy"], "macro F1": m["product"]["macro_f1"],
                     "dispute PR-AUC": disp.get("pr_auc"), "ms / complaint": m.get("ms_per_doc"),
                     "USD / 1000 complaints": m.get("cost_usd_per_1000_complaints")})
    if rows:
        st.dataframe(pd.DataFrame(rows).round(3), hide_index=True)
        if base:
            st.caption(f"Dispute base rate is {base:.1%}. A PR-AUC near that value means no skill. "
                       "Speeds are CPU unless the model name says gpu; the LLM row is scored on a 500-complaint sample.")
    st.markdown((ROOT / "reports" / "MODEL_CARD.md").read_text() if (ROOT / "reports" / "MODEL_CARD.md").exists()
                else "Model card not found.")

with tab_monitor:
    st.subheader("Live drift check")
    st.caption("Compares logged predictions with the training data (PSI < 0.10 ok, 0.10–0.25 warning, > 0.25 alert).")
    rep = monitor.report()
    st.json(rep)
