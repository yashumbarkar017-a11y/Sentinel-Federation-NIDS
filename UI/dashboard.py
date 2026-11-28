"""
dashboard.py
============
Sentinel Federation Streamlit dashboard.

Integrated components:
- Blockchain audit ledger
- Federated XGBoost ensemble
- CKKS/TenSEAL training status
- Verified global model
- SHAP/XAI
- Raw CICFlowMeter CSV preprocessing using the supplied
  scaler.pkl, label_encoder.pkl and columns_to_drop.pkl
- Individual-flow explanation
- Attacker IP and timeline analytics
"""

from __future__ import annotations

import sys
from pathlib import Path

# dashboard.py lives in UI/, project modules live one level above.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json
import os
import pickle

import numpy as np
import pandas as pd
import streamlit as st

import config
from blockchain.blockchain import Blockchain
from blockchain.model_registry import ModelRegistry
from federated.dataset_partition import DatasetPartitioner
from xai.explainer import XAIExplainer
from preprocessing.preprocess import Preprocessor


st.set_page_config(
    page_title="Sentinel Federation",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = os.path.join(
    config.MODELS_DIR,
    "global_model.pkl",
)


# ============================================================
# THEME
# ============================================================

st.markdown(
    """
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&family=Space+Grotesk:wght@500;600;700&display=swap" rel="stylesheet">
    <style>
    :root{
        --bg:#0B0E14; --panel:#12161F; --panel-raised:#181D29; --panel-hover:#1E2434;
        --border:#232A3B; --border-strong:#323B52;
        --paper:#E9E6DC; --muted:#7C8698; --muted-dim:#535E74;
        --amber:#E8A53E; --amber-dim:#4A3B22;
        --teal:#4FA093;  --teal-dim:#1E3A35;
        --red:#E1604F;   --red-dim:#3D2422;
        --blue:#5C8DE0;  --blue-dim:#20304F;
        --radius:10px;
    }
    html, body, [class*="css"]{font-family:'IBM Plex Sans',sans-serif;}
    h1,h2,h3{font-family:'Space Grotesk',sans-serif !important;letter-spacing:-.01em;color:var(--paper);}
    code,pre,.stCode{font-family:'IBM Plex Mono',monospace !important;}
    /* base surface — a faint circuit-trace grid instead of a flat fill */
    .stApp{
        background-color:var(--bg);
        background-image:
            linear-gradient(rgba(233,230,220,0.028) 1px, transparent 1px),
            linear-gradient(90deg, rgba(233,230,220,0.028) 1px, transparent 1px);
        background-size:34px 34px;
        background-attachment:fixed;
    }
    .block-container{padding-top:2.6rem;max-width:1240px;}
    :focus-visible{outline:2px solid var(--amber) !important;outline-offset:2px;}
    /* ---------- sidebar ---------- */
    section[data-testid="stSidebar"]{background:var(--panel);border-right:1px solid var(--border);}
    section[data-testid="stSidebar"] .stRadio label{font-size:13.5px;padding:2px 0;}
    section[data-testid="stSidebar"] hr{border-color:var(--border);}
    .sf-brand{display:flex;align-items:center;gap:9px;margin-bottom:2px;}
    .sf-brand-mark{width:26px;height:26px;border-radius:6px;background:linear-gradient(155deg,var(--teal),var(--blue));flex-shrink:0;}
    .sf-brand-name{font-family:'Space Grotesk',sans-serif;font-weight:600;font-size:16.5px;color:var(--paper);}
    .sf-brand-sub{color:var(--muted);font-size:12.5px;margin:2px 0 14px 35px;}
    .sf-sidebar-status{background:var(--panel-raised);border:1px solid var(--border);border-radius:8px;padding:10px 12px;margin-top:4px;}
    .sf-status-row{display:flex;align-items:center;gap:8px;font-size:12.5px;color:var(--paper);}
    .sf-status-row + .sf-status-row{margin-top:6px;}
    .sf-status-muted{color:var(--muted);padding-left:16px;}
    .sf-dot{width:7px;height:7px;border-radius:50%;flex-shrink:0;}
    .sf-dot-live{background:var(--teal);box-shadow:0 0 0 0 rgba(79,160,147,.55);animation:sf-pulse 2.2s ease-out infinite;}
    .sf-dot-down{background:var(--red);}
    @keyframes sf-pulse{
        0%{box-shadow:0 0 0 0 rgba(79,160,147,.45);}
        70%{box-shadow:0 0 0 7px rgba(79,160,147,0);}
        100%{box-shadow:0 0 0 0 rgba(79,160,147,0);}
    }
    @media (prefers-reduced-motion: reduce){.sf-dot-live{animation:none;}}
    /* ---------- module header (replaces eyebrow/title/sub pattern) ---------- */
    .sf-module{margin-bottom:6px;}
    .sf-kicker{
        display:inline-flex;align-items:center;gap:7px;
        font-family:'IBM Plex Mono',monospace;font-size:12px;color:var(--muted);
        background:var(--panel-raised);border:1px solid var(--border);border-left:3px solid var(--amber);
        border-radius:5px;padding:4px 10px;margin-bottom:14px;
    }
    .sf-module-title{font-size:30px;font-weight:600;margin:0 0 8px;line-height:1.15;}
    .sf-module-desc{color:var(--muted);font-size:14.5px;max-width:700px;line-height:1.55;margin:0 0 22px;}
    /* ---------- status ticker (live hero readout) ---------- */
    .sf-ticker{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:24px;}
    .sf-badge{
        display:inline-flex;align-items:center;gap:7px;
        font-size:12.5px;font-weight:500;padding:6px 12px;border-radius:100px;
        border:1px solid var(--border-strong);color:var(--paper);
    }
    .sf-badge .dot{width:6px;height:6px;border-radius:50%;}
    .sf-badge-success{background:var(--teal-dim);border-color:#2E5850;}
    .sf-badge-success .dot{background:var(--teal);}
    .sf-badge-warning{background:var(--amber-dim);border-color:#6B5730;}
    .sf-badge-warning .dot{background:var(--amber);}
    .sf-badge-danger{background:var(--red-dim);border-color:#6B3A34;}
    .sf-badge-danger .dot{background:var(--red);}
    .sf-badge-info{background:var(--blue-dim);border-color:#3A4E76;}
    .sf-badge-info .dot{background:var(--blue);}
    /* ---------- metrics ---------- */
    div[data-testid="stMetric"]{
        background:var(--panel);border:1px solid var(--border);border-radius:var(--radius);
        padding:14px 16px;
    }
    div[data-testid="stMetricValue"]{font-family:'Space Grotesk',sans-serif;color:var(--paper);font-size:22px;}
    div[data-testid="stMetricLabel"]{color:var(--muted);text-transform:none;font-size:12.5px;}
    /* ---------- expanders / dataframes / json ---------- */
    div[data-testid="stExpander"]{background:var(--panel);border:1px solid var(--border);border-radius:var(--radius);}
    div[data-testid="stExpander"] summary{font-size:13.5px;}
    div[data-testid="stDataFrame"]{border:1px solid var(--border);border-radius:8px;overflow:hidden;}
    div[data-testid="stJson"]{background:var(--panel-raised) !important;border:1px solid var(--border);border-radius:8px;}
    /* ---------- buttons / inputs ---------- */
    .stButton>button,.stDownloadButton>button{
        background:var(--panel-raised);border:1px solid var(--border-strong);color:var(--paper);
        border-radius:8px;font-size:13.5px;
    }
    .stButton>button:hover,.stDownloadButton>button:hover{border-color:var(--amber);color:var(--amber);}
    div[data-testid="stFileUploaderDropzone"]{background:var(--panel);border:1px dashed var(--border-strong);border-radius:var(--radius);}
    /* ---------- alerts: quieter, bordered rather than filled ---------- */
    div[data-testid="stAlertContentSuccess"]{color:var(--paper);}
    div[data-testid="stAlert"]{border-radius:9px;border:1px solid var(--border);}
    /* ---------- pipeline sequence ---------- */
    .sf-stage{display:flex;gap:16px;padding:16px 4px;border-bottom:1px solid var(--border);}
    .sf-stage:first-child{padding-top:4px;}
    .sf-stage:last-child{border-bottom:none;}
    .sf-stage .n{
        flex-shrink:0;width:34px;height:34px;border-radius:8px;
        background:var(--panel-raised);border:1px solid var(--border-strong);
        display:flex;align-items:center;justify-content:center;
        color:var(--amber);font-family:'IBM Plex Mono',monospace;font-size:12px;
    }
    .sf-stage .t{font-family:'Space Grotesk',sans-serif;font-weight:600;font-size:14.5px;margin:0 0 3px;color:var(--paper);}
    .sf-stage .b{color:var(--muted);font-size:13px;max-width:720px;line-height:1.5;}
    .sf-hash{font-family:'IBM Plex Mono',monospace;font-size:12.5px;color:var(--teal);background:var(--teal-dim);padding:2px 6px;border-radius:4px;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# HTML COMPONENT HELPERS
# ============================================================

def module_header(kicker: str, title: str, description: str) -> None:
    """Renders the page kicker, title and description as one unit,
    replacing the tracked-uppercase eyebrow pattern with a bordered tag."""
    st.markdown(
        f"""
        <div class="sf-module">
            <div class="sf-kicker">{kicker}</div>
            <h1 class="sf-module-title">{title}</h1>
            <p class="sf-module-desc">{description}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def badge(label: str, kind: str = "info") -> str:
    return f'<span class="sf-badge sf-badge-{kind}"><span class="dot"></span>{label}</span>'


def render_ticker(*badges: str) -> None:
    st.markdown(
        f'<div class="sf-ticker">{"".join(badges)}</div>',
        unsafe_allow_html=True,
    )


# ============================================================
# LOADERS
# ============================================================

@st.cache_resource
def load_blockchain():
    return Blockchain()


def load_history():
    """
    Read the latest round history on every Streamlit rerun.
    This avoids displaying stale cached training metrics.
    """
    path = os.path.join(config.METADATA_DIR, "round_history.json")

    if not os.path.exists(path):
        return []

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if not isinstance(data, list):
            st.warning("Training history JSON is not a list.")
            return []

        return data

    except (OSError, json.JSONDecodeError) as exc:
        st.error(f"Could not read federated training history: {exc}")
        return []


@st.cache_resource
def load_preprocessor():
    # Artifacts are placed in project/models/.
    return Preprocessor(
        Path(PROJECT_ROOT) / "models"
    )


def load_model_bundle():
    if not os.path.exists(MODEL_PATH):
        return None
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


@st.cache_resource
def load_xai_explainer(model_path: str, model_version: str):
    with open(model_path, "rb") as f:
        bundle = pickle.load(f)

    X_reference, _, feature_names = (
        DatasetPartitioner().load_global_test()
    )

    return XAIExplainer.from_background_frame(
        bundle,
        feature_names,
        X_reference,
        top_features=config.XAI_TOP_FEATURES,
    )


def weighted_predict_proba(bundle, X: np.ndarray) -> np.ndarray:
    total = None

    for client_id, booster in bundle["client_models"].items():
        weight = bundle["client_weights"].get(client_id, 0.0)

        if weight == 0:
            continue

        proba = weight * booster.predict_proba(X)
        total = proba if total is None else total + proba

    if total is None:
        raise RuntimeError(
            "No weighted client models are available."
        )

    return total


# ============================================================
# GLOBAL STATE
# ============================================================

blockchain = load_blockchain()
history = load_history()
registry = ModelRegistry(blockchain)

verification = (
    registry.verify_model(MODEL_PATH)
    if os.path.exists(MODEL_PATH)
    else {
        "verified": False,
        "status": "MISSING_MODEL",
    }
)


PIPELINE_STAGES = [
    ("01", "Local training",
     "Each organization trains on its own traffic logs. Raw packets and flow records never leave the premises."),
    ("02", "Homomorphic encryption",
     "Model updates are encrypted under CKKS before leaving the organization."),
    ("03", "Secure aggregation",
     "The server computes a weighted average of encrypted updates and decrypts only the final aggregate."),
    ("04", "Blockchain submission",
     "SHA-256 fingerprints of encrypted updates and the global model are written to the audit ledger."),
    ("05", "Global model distribution",
     "The verified global model and SHAP artifacts are available for the next round."),
]


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown(
        """
        <div class="sf-brand">
            <div class="sf-brand-mark"></div>
            <div class="sf-brand-name">Sentinel Federation</div>
        </div>
        <div class="sf-brand-sub">Privacy-preserving multi-org IDS</div>
        """,
        unsafe_allow_html=True,
    )

    page = st.radio(
        "Section",
        [
            "Overview",
            "Pipeline & Ledger",
            "Detection & XAI",
            "Classify a flow",
        ],
        label_visibility="collapsed",
    )

    st.markdown("---")

    _chain_ok = blockchain.validate_chain()
    _round_no = history[-1]["round_num"] if history else "—"

    st.markdown(
        f"""
        <div class="sf-sidebar-status">
            <div class="sf-status-row">
                <span class="sf-dot {'sf-dot-live' if _chain_ok else 'sf-dot-down'}"></span>
                <span>Ledger {'nominal' if _chain_ok else 'compromised'}</span>
            </div>
            <div class="sf-status-row sf-status-muted">
                {config.NUM_CLIENTS} participating orgs, round {_round_no}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# OVERVIEW
# ============================================================

def page_overview():
    module_header(
        "Overview",
        "Security & training status",
        "Live status of the audit ledger, the currently registered global "
        "model, and every completed federated training round.",
    )

    chain_ok = blockchain.validate_chain()

    render_ticker(
        badge("Ledger valid" if chain_ok else "Ledger invalid",
              "success" if chain_ok else "danger"),
        badge(
            "Model verified" if verification["verified"]
            else verification["status"].replace("_", " ").title(),
            "success" if verification["verified"] else "warning",
        ),
        badge(
            f"Round {history[-1]['round_num']}" if history else "No rounds yet",
            "info",
        ),
        badge(f"{len(blockchain.blocks)} blocks recorded", "info"),
    )

    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric(
        "Blockchain",
        "✓ VALID" if blockchain.validate_chain() else "⚠ INVALID",
    )
    c2.metric(
        "Model",
        "✓ VERIFIED" if verification["verified"]
        else f"⚠ {verification['status']}",
    )
    c3.metric(
        "Training Round",
        history[-1]["round_num"] if history else "—",
    )
    c4.metric("Total Blocks", len(blockchain.blocks))
    c5.metric(
        "Model Version",
        verification.get("model_version", "—"),
    )

    if verification["verified"]:
        st.success(
            f"Model integrity confirmed. SHA-256 fingerprint: "
            f"`{verification['current_hash'][:32]}…`"
        )
    else:
        st.warning(
            "Model integrity could not be confirmed, or no model is "
            "registered yet. Inference stays disabled until a verified "
            "model is available."
        )

    if history:
        st.subheader("Federated training history")

        rows = []
        for r in history:
            gm = r.get("global_metrics", {})
            rows.append({
                "Round": r.get("round_num"),
                "Accuracy": gm.get("accuracy"),
                "Macro Precision": gm.get("precision_macro"),
                "Macro Recall": gm.get("recall_macro"),
                "Macro F1": gm.get("f1_macro"),
                "ROC-AUC": gm.get("roc_auc"),
                "Loss": gm.get("loss"),
                "HE Validation": "PASSED" if r.get("validation_passed") else "FAILED",
                "Blockchain": r.get("blockchain_status", "UNKNOWN"),
                "Global Model Hash": str(r.get("global_model_hash", ""))[:16],
            })

        hist_df = pd.DataFrame(rows).sort_values("Round")
        latest = hist_df.iloc[-1]

        m1, m2, m3, m4 = st.columns(4)
        for col, label, key in [
            (m1, "Global Accuracy", "Accuracy"),
            (m2, "Macro Precision", "Macro Precision"),
            (m3, "Macro Recall", "Macro Recall"),
            (m4, "Macro F1", "Macro F1"),
        ]:
            value = latest[key]
            col.metric(label, f"{float(value):.2%}" if pd.notna(value) else "N/A")

        st.caption(
            f"{len(hist_df)} completed communication rounds "
            f"· latest round: {int(latest['Round'])}"
        )

        st.subheader("Global model performance by round")
        metric_columns = ["Accuracy", "Macro Precision", "Macro Recall", "Macro F1"]
        chart_df = hist_df.set_index("Round")[metric_columns].apply(
            pd.to_numeric, errors="coerce"
        )
        st.line_chart(
            chart_df,
            y_label="Score",
            x_label="Communication round",
        )

        if "Loss" in hist_df.columns and hist_df["Loss"].notna().any():
            st.subheader("Global model loss by round")
            loss_df = hist_df.set_index("Round")[["Loss"]].apply(
                pd.to_numeric, errors="coerce"
            )
            st.line_chart(
                loss_df,
                y_label="Loss",
                x_label="Communication round",
            )

        st.subheader("Complete round-by-round results")
        st.dataframe(hist_df, use_container_width=True, hide_index=True)

        st.download_button(
            "Download federated training history (CSV)",
            data=hist_df.to_csv(index=False).encode("utf-8"),
            file_name="federated_training_history.csv",
            mime="text/csv",
        )
    else:
        st.info(
            "No training rounds recorded yet. "
            "Run `python train.py` to produce "
            "`outputs/metadata/round_history.json`."
        )


# ============================================================
# PIPELINE & LEDGER
# ============================================================

def page_pipeline():
    module_header(
        "How a flow gets classified",
        "Pipeline & audit ledger",
        "The ledger stores hashes and metadata only, never raw network "
        "data, homomorphic-encryption secret keys, or model binaries.",
    )

    stages_html = "".join(
        f'<div class="sf-stage"><div class="n">{n}</div>'
        f'<div><div class="t">{t}</div><div class="b">{b}</div></div></div>'
        for n, t, b in PIPELINE_STAGES
    )

    st.markdown(
        f"<div>{stages_html}</div>",
        unsafe_allow_html=True,
    )

    st.subheader("Blockchain explorer")

    for block in blockchain.blocks:
        event = block.data.get("event", "UNKNOWN")
        with st.expander(
            f"Block #{block.index} — {event}",
            expanded=(
                block.index == blockchain.latest_block.index
            ),
        ):
            st.json(block.to_dict())

    st.markdown("<br>", unsafe_allow_html=True)
    render_ticker(
        badge("Blockchain valid", "success")
        if blockchain.validate_chain()
        else badge("Blockchain invalid — do not trust registered models", "danger")
    )


# ============================================================
# XAI
# ============================================================

def page_xai():
    module_header(
        "SHAP, TreeSHAP, global model",
        "Detection & explainability",
        "SHAP explains the verified global XGBoost ensemble. Feature "
        "contributions describe the model's decision; they do not prove "
        "causation.",
    )

    importance_csv = os.path.join(
        config.XAI_DIR,
        "global_feature_importance.csv",
    )
    importance_png = os.path.join(
        config.XAI_DIR,
        "global_feature_importance.png",
    )
    summary_png = os.path.join(
        config.XAI_DIR,
        "shap_summary.png",
    )
    xai_metadata_path = os.path.join(
        config.XAI_METADATA_DIR,
        "xai_metadata.json",
    )

    if (
        verification["verified"]
        and os.path.exists(importance_csv)
    ):
        importance_df = pd.read_csv(importance_csv)

        col_a, col_b = st.columns(2)

        with col_a:
            if os.path.exists(importance_png):
                st.image(
                    importance_png,
                    caption="Global SHAP feature importance",
                    use_container_width=True,
                )

            st.dataframe(
                importance_df.head(
                    max(
                        10,
                        config.XAI_TOP_FEATURES,
                    )
                ),
                use_container_width=True,
                hide_index=True,
            )

        with col_b:
            if os.path.exists(summary_png):
                st.image(
                    summary_png,
                    caption="SHAP summary / beeswarm",
                    use_container_width=True,
                )

        if os.path.exists(xai_metadata_path):
            with st.expander("XAI metadata"):
                with open(
                    xai_metadata_path,
                    "r",
                    encoding="utf-8",
                ) as f:
                    st.json(json.load(f))
    else:
        st.info(
            "Global XAI artifacts are not available yet. "
            "Run `python explain.py` after a verified model is registered."
        )


# ============================================================
# CLASSIFY
# ============================================================

def page_classify():
    module_header(
        "Raw CICFlowMeter, preprocessing, XGBoost, SHAP",
        "Classify a flow",
        "Upload a raw CICFlowMeter-style CSV. The fitted preprocessing "
        "artifacts drop unused columns, enforce the trained 70-feature "
        "order, scale the features, decode model labels, and run the "
        "verified global model.",
    )

    uploaded = st.file_uploader(
        "Upload a raw flow CSV",
        type=["csv"],
    )

    if uploaded is None:
        return

    if not verification["verified"]:
        st.error(
            "Inference blocked because the registered global model "
            "cannot be verified."
        )
        return

    try:
        df = pd.read_csv(uploaded)

        if df.empty:
            st.error("The uploaded CSV is empty.")
            return

        pre = load_preprocessor()

        X, report = pre.transform(df)

        if report.missing_required_columns:
            st.error(
                f"CSV validation failed: "
                f"{len(report.missing_required_columns)} required "
                "model features are missing after preprocessing."
            )
            st.write("Missing required features:")
            st.code(
                "\n".join(
                    report.missing_required_columns[:50]
                )
            )
            return

        with st.expander(
            f"Preprocessing applied — {report.rows_in} rows in, "
            f"{len(X)} usable"
        ):
            st.write(
                f"**Features used:** {len(pre.feature_names)}"
            )
            st.write(
                f"**ID/metadata columns dropped:** "
                f"{report.dropped_id_columns or 'none present'}"
            )
            st.write(
                f"**Known unused columns dropped:** "
                f"{report.dropped_known_unused_columns or 'none present'}"
            )
            st.write(
                f"**Extra columns ignored:** "
                f"{report.extra_unknown_columns or 'none present'}"
            )

            if report.rows_dropped_non_numeric:
                st.warning(
                    f"{report.rows_dropped_non_numeric} rows contained "
                    "non-numeric or non-finite feature values and were skipped."
                )

        if len(X) == 0:
            st.error(
                "No usable rows remained after preprocessing."
            )
            return

        bundle = load_model_bundle()

        if bundle is None:
            st.error(
                f"Global model not found: {MODEL_PATH}"
            )
            return

        proba = weighted_predict_proba(
            bundle,
            X,
        )

        classes = np.asarray(
            bundle["classes"]
        )

        pred_ids = classes[
            np.argmax(
                proba,
                axis=1,
            )
        ]

        # Decode the integer model class IDs back to CIC-IDS2018 labels.
        pred = pre.decode_labels(
            pred_ids
        )

        confidence = np.max(
            proba,
            axis=1,
        )

        # Keep rows aligned with preprocessing.
        # The preprocessor drops invalid rows but preserves original indices
        # conceptually through the valid mask. Reconstruct the same valid rows.
        work = df.copy()

        removable = {
            "Flow ID",
            "Src IP",
            "Dst IP",
            "Source IP",
            "Destination IP",
            "Timestamp",
            "Label",
        }

        for col in pre.columns_to_drop:
            if col in work.columns:
                work = work.drop(
                    columns=col
                )

        for col in removable:
            if col in work.columns:
                work = work.drop(
                    columns=col
                )

        numeric = (
            work[pre.feature_names]
            .apply(
                pd.to_numeric,
                errors="coerce",
            )
            .to_numpy(
                dtype=np.float64
            )
        )

        valid_mask = np.isfinite(
            numeric
        ).all(axis=1)

        valid_indices = df.index[valid_mask]

        result = df.loc[
            valid_indices
        ].copy()

        result["Prediction"] = pred
        result["Confidence"] = confidence

        benign_label = (
            "Benign"
            if "Benign"
            in pre.label_encoder.classes_
            else pre.label_encoder.classes_[0]
        )

        benign_count = int(
            (pred == benign_label).sum()
        )

        attack_count = int(
            len(pred) - benign_count
        )

        m1, m2, m3 = st.columns(3)

        m1.metric(
            "Flows Analyzed",
            len(pred),
        )
        m2.metric(
            "Benign",
            benign_count,
        )
        m3.metric(
            "Detected Attacks",
            attack_count,
        )

        st.subheader("Attack distribution")

        st.bar_chart(
            pd.Series(
                pred,
                name="Prediction",
            ).value_counts().sort_index()
        )

        st.subheader("Detailed predictions")

        preferred = [
            c
            for c in [
                "Flow ID",
                "Src IP",
                "Source IP",
                "Dst IP",
                "Destination IP",
                "Timestamp",
                "Time",
                "Label",
                "Prediction",
                "Confidence",
            ]
            if c in result.columns
        ]

        if preferred:
            st.dataframe(
                result[preferred],
                use_container_width=True,
            )
        else:
            st.dataframe(
                result[
                    [
                        "Prediction",
                        "Confidence",
                    ]
                ],
                use_container_width=True,
            )

        # --------------------------------------------------------
        # Individual SHAP
        # --------------------------------------------------------

        st.subheader("Explain individual prediction")

        selected_row = st.selectbox(
            "Select flow to explain",
            options=list(
                range(len(result))
            ),
            format_func=lambda i: (
                f"Row {i} — "
                f"prediction={pred[i]} — "
                f"confidence={confidence[i]:.2%}"
            ),
        )

        if selected_row is not None:
            try:
                xai = load_xai_explainer(
                    MODEL_PATH,
                    str(
                        verification.get(
                            "model_version",
                            bundle.get(
                                "model_version",
                                "",
                            ),
                        )
                    ),
                )

                local = xai.local_explanation(
                    X[selected_row],
                    prediction=(
                        pred[selected_row].item()
                        if hasattr(
                            pred[selected_row],
                            "item",
                        )
                        else pred[selected_row]
                    ),
                    confidence=float(
                        confidence[selected_row]
                    ),
                    reference_X=xai.background,
                )

                c1, c2 = st.columns(2)

                c1.metric(
                    "Prediction",
                    str(local.prediction),
                )
                c2.metric(
                    "Confidence",
                    f"{local.confidence:.2%}",
                )

                st.write(
                    "**Top contributing features**"
                )

                feature_table = pd.DataFrame(
                    local.top_features
                )

                if not feature_table.empty:
                    cols = [
                        c
                        for c in [
                            "feature",
                            "value",
                            "shap_value",
                            "direction",
                        ]
                        if c in feature_table.columns
                    ]

                    st.dataframe(
                        feature_table[cols],
                        use_container_width=True,
                        hide_index=True,
                    )

                st.write(
                    "**Human-readable explanation**"
                )
                st.info(
                    local.human_readable
                )

                if local.positive_features:
                    st.write(
                        "**Features pushing toward the prediction**"
                    )
                    positive_df = pd.DataFrame(
                        local.positive_features
                    )
                    cols = [
                        c
                        for c in [
                            "feature",
                            "value",
                            "shap_value",
                        ]
                        if c in positive_df.columns
                    ]
                    st.dataframe(
                        positive_df[cols],
                        use_container_width=True,
                        hide_index=True,
                    )

                if local.negative_features:
                    st.write(
                        "**Features pushing away from the prediction**"
                    )
                    negative_df = pd.DataFrame(
                        local.negative_features
                    )
                    cols = [
                        c
                        for c in [
                            "feature",
                            "value",
                            "shap_value",
                        ]
                        if c in negative_df.columns
                    ]
                    st.dataframe(
                        negative_df[cols],
                        use_container_width=True,
                        hide_index=True,
                    )

            except Exception as exc:
                st.error(
                    f"XAI explanation failed: {exc}"
                )

        # --------------------------------------------------------
        # Attacker IP analytics
        # --------------------------------------------------------

        ip_col = next(
            (
                c
                for c in [
                    "Src IP",
                    "Source IP",
                    "src_ip",
                    "source_ip",
                ]
                if c in result.columns
            ),
            None,
        )

        if ip_col:
            st.subheader(
                "Top attacker IPs"
            )

            attacks = result.loc[
                result["Prediction"] != benign_label
            ]

            if not attacks.empty:
                st.dataframe(
                    attacks.groupby(ip_col)
                    .size()
                    .sort_values(
                        ascending=False
                    )
                    .head(20)
                    .rename(
                        "Detected Attacks"
                    ),
                    use_container_width=True,
                )
            else:
                st.info(
                    "No attacks were detected."
                )
        else:
            st.info(
                "Source-IP analytics are unavailable because "
                "the uploaded CSV has no IP columns."
            )

        # --------------------------------------------------------
        # Timeline
        # --------------------------------------------------------

        time_col = next(
            (
                c
                for c in [
                    "Timestamp",
                    "Time",
                    "timestamp",
                    "time",
                ]
                if c in result.columns
            ),
            None,
        )

        if time_col:
            st.subheader("Attack timeline")

            tmp = result.copy()

            tmp[time_col] = pd.to_datetime(
                tmp[time_col],
                errors="coerce",
            )

            tmp = tmp.dropna(
                subset=[time_col]
            )

            if not tmp.empty:
                timeline = (
                    tmp.assign(
                        IsAttack=(
                            tmp["Prediction"]
                            != benign_label
                        )
                    )
                    .set_index(time_col)["IsAttack"]
                    .resample("1min")
                    .sum()
                )

                st.line_chart(
                    timeline
                )
            else:
                st.info(
                    "No valid timestamps were found."
                )
        else:
            st.info(
                "Attack timeline is unavailable because "
                "no timestamp column is present."
            )

    except Exception as exc:
        st.error(
            f"Inference failed: {exc}"
        )


# ============================================================
# ROUTING
# ============================================================

PAGES = {
    "Overview": page_overview,
    "Pipeline & Ledger": page_pipeline,
    "Detection & XAI": page_xai,
    "Classify a flow": page_classify,
}

PAGES[page]()