import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Bias Audit Tool",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Styling ───────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #f8f9fa; }
    .metric-card {
        background: white;
        border-radius: 10px;
        padding: 20px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        margin-bottom: 16px;
    }
    .pass-badge {
        background-color: #d4edda;
        color: #155724;
        padding: 4px 12px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.85em;
    }
    .fail-badge {
        background-color: #f8d7da;
        color: #721c24;
        padding: 4px 12px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.85em;
    }
    .warn-badge {
        background-color: #fff3cd;
        color: #856404;
        padding: 4px 12px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.85em;
    }
    .report-box {
        background: white;
        border-left: 5px solid #2E4057;
        padding: 20px 24px;
        border-radius: 6px;
        font-family: monospace;
        font-size: 0.88em;
        line-height: 1.7;
        white-space: pre-wrap;
    }
    h1, h2, h3 { color: #2E4057; }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        height: 44px;
        padding: 0 20px;
        border-radius: 8px 8px 0 0;
        font-weight: 500;
    }
</style>
""", unsafe_allow_html=True)

# ── Data loading ──────────────────────────────────────────────────────────────
COMPAS_URL = (
    "https://raw.githubusercontent.com/propublica/compas-analysis/"
    "master/compas-scores-two-years.csv"
)

@st.cache_data
def load_compas():
    df = pd.read_csv(COMPAS_URL)
    # Standard ProPublica filtering
    df = df[
        (df["days_b_screening_arrest"] <= 30) &
        (df["days_b_screening_arrest"] >= -30) &
        (df["is_recid"] != -1) &
        (df["c_charge_degree"] != "O") &
        (df["score_text"] != "N/A")
    ].copy()
    # Binary prediction: COMPAS score >= 5 = "High Risk" = predicted recidivism
    df["predicted"] = (df["decile_score"] >= 5).astype(int)
    df["actual"] = df["two_year_recid"]
    # Simplify age categories
    df["age_cat"] = df["age_cat"].replace({
        "Less than 25": "Under 25",
        "25 - 45": "25–45",
        "Greater than 45": "Over 45"
    })
    return df

# ── Fairness metrics ──────────────────────────────────────────────────────────
def compute_metrics(df, protected_col, privileged_group, unprivileged_group):
    priv = df[df[protected_col] == privileged_group]
    unpriv = df[df[protected_col] == unprivileged_group]

    def rates(subset):
        tp = ((subset["predicted"] == 1) & (subset["actual"] == 1)).sum()
        tn = ((subset["predicted"] == 0) & (subset["actual"] == 0)).sum()
        fp = ((subset["predicted"] == 1) & (subset["actual"] == 0)).sum()
        fn = ((subset["predicted"] == 0) & (subset["actual"] == 1)).sum()
        total = len(subset)
        pos_pred = (tp + fp) / total if total > 0 else 0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
        acc = (tp + tn) / total if total > 0 else 0
        return {"pos_pred": pos_pred, "fpr": fpr, "fnr": fnr, "tpr": tpr, "acc": acc, "n": total}

    p = rates(priv)
    u = rates(unpriv)

    dp_diff = u["pos_pred"] - p["pos_pred"]
    di_ratio = u["pos_pred"] / p["pos_pred"] if p["pos_pred"] > 0 else None
    fpr_diff = u["fpr"] - p["fpr"]
    fnr_diff = u["fnr"] - p["fnr"]
    tpr_diff = u["tpr"] - p["tpr"]
    acc_diff = u["acc"] - p["acc"]

    return {
        "privileged": p,
        "unprivileged": u,
        "dp_diff": dp_diff,
        "di_ratio": di_ratio,
        "fpr_diff": fpr_diff,
        "fnr_diff": fnr_diff,
        "tpr_diff": tpr_diff,
        "acc_diff": acc_diff,
    }

def verdict(value, threshold=0.1, higher_is_worse=True):
    """Return PASS/WARN/FAIL badge based on magnitude."""
    mag = abs(value) if value is not None else 0
    if mag <= threshold * 0.5:
        return "PASS", "pass-badge"
    elif mag <= threshold:
        return "WARN", "warn-badge"
    else:
        return "FAIL", "fail-badge"

def di_verdict(ratio):
    if ratio is None:
        return "N/A", "warn-badge"
    if 0.8 <= ratio <= 1.25:
        return "PASS", "pass-badge"
    elif 0.7 <= ratio <= 1.4:
        return "WARN", "warn-badge"
    else:
        return "FAIL", "fail-badge"

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/5/56/White_shark.jpg/1px-white.png", width=1)
    st.markdown("## ⚖️ AI Bias Audit Tool")
    st.markdown("**Dataset:** COMPAS Recidivism Scores  \n**Source:** ProPublica (2016)")
    st.markdown("---")

    st.markdown("### 🔍 Audit Configuration")

    protected_options = {
        "Race": ("race", "Caucasian", "African-American"),
        "Sex": ("sex", "Male", "Female"),
        "Age Category": ("age_cat", "25–45", "Under 25"),
    }

    selected_attr = st.selectbox(
        "Protected Attribute",
        list(protected_options.keys()),
        help="The demographic characteristic to audit for bias"
    )

    col_name, default_priv, default_unpriv = protected_options[selected_attr]

    st.markdown("---")
    st.markdown("### 📋 Thresholds (NIST AI RMF)")
    dp_threshold = st.slider("Demographic Parity Tolerance", 0.0, 0.3, 0.1, 0.01,
                              help="Maximum acceptable difference in positive prediction rates")
    fpr_threshold = st.slider("FPR Difference Tolerance", 0.0, 0.3, 0.1, 0.01,
                               help="Maximum acceptable difference in false positive rates")
    st.markdown("---")
    st.caption("Built for AI governance demonstration. Methodology follows ProPublica's COMPAS analysis and NIST AI RMF MAP/MEA functions.")

# ── Load data ─────────────────────────────────────────────────────────────────
with st.spinner("Loading COMPAS dataset from ProPublica..."):
    try:
        df = load_compas()
        data_loaded = True
    except Exception as e:
        st.error(f"Could not load dataset. Check your internet connection.\n\n{e}")
        data_loaded = False

if not data_loaded:
    st.stop()

# Get groups for selected attribute
groups = sorted(df[col_name].dropna().unique().tolist())
priv_group = st.sidebar.selectbox("Privileged Group", groups,
                                   index=groups.index(default_priv) if default_priv in groups else 0)
unpriv_group = st.sidebar.selectbox("Reference Group (Audited)", groups,
                                     index=groups.index(default_unpriv) if default_unpriv in groups else 1)

if priv_group == unpriv_group:
    st.warning("Please select two different groups.")
    st.stop()

# Compute metrics
metrics = compute_metrics(df, col_name, priv_group, unpriv_group)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("# ⚖️ AI Bias Audit Tool")
st.markdown(
    f"**Auditing:** COMPAS Recidivism Risk Score  •  "
    f"**Protected attribute:** {selected_attr}  •  "
    f"**Comparing:** {unpriv_group} vs. {priv_group}  •  "
    f"**Records analyzed:** {len(df[df[col_name].isin([priv_group, unpriv_group])]):,}"
)
st.markdown("---")

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["📊 Fairness Metrics", "🔬 Data Overview", "📄 Audit Report"])

# ════════════════════════════════════════════════════════
# TAB 1: FAIRNESS METRICS
# ════════════════════════════════════════════════════════
with tab1:
    p = metrics["privileged"]
    u = metrics["unprivileged"]

    # ── Summary scorecard ─────────────────────────────
    st.markdown("### Summary Scorecard")
    c1, c2, c3, c4 = st.columns(4)

    dp_v, dp_cls = verdict(metrics["dp_diff"], dp_threshold)
    di_v, di_cls = di_verdict(metrics["di_ratio"])
    fpr_v, fpr_cls = verdict(metrics["fpr_diff"], fpr_threshold)
    fnr_v, fnr_cls = verdict(metrics["fnr_diff"], fpr_threshold)

    with c1:
        st.markdown(f"""<div class="metric-card">
            <div style="font-size:0.8em;color:#666;margin-bottom:6px">DEMOGRAPHIC PARITY</div>
            <div style="font-size:2em;font-weight:700;color:#2E4057">{metrics['dp_diff']:+.3f}</div>
            <div style="margin-top:8px"><span class="{dp_cls}">{dp_v}</span></div>
            <div style="font-size:0.75em;color:#888;margin-top:8px">Threshold ±{dp_threshold:.2f}</div>
        </div>""", unsafe_allow_html=True)

    with c2:
        di_display = f"{metrics['di_ratio']:.3f}" if metrics['di_ratio'] else "N/A"
        st.markdown(f"""<div class="metric-card">
            <div style="font-size:0.8em;color:#666;margin-bottom:6px">DISPARATE IMPACT RATIO</div>
            <div style="font-size:2em;font-weight:700;color:#2E4057">{di_display}</div>
            <div style="margin-top:8px"><span class="{di_cls}">{di_v}</span></div>
            <div style="font-size:0.75em;color:#888;margin-top:8px">Threshold 0.80 – 1.25</div>
        </div>""", unsafe_allow_html=True)

    with c3:
        st.markdown(f"""<div class="metric-card">
            <div style="font-size:0.8em;color:#666;margin-bottom:6px">FALSE POSITIVE RATE DIFF</div>
            <div style="font-size:2em;font-weight:700;color:#2E4057">{metrics['fpr_diff']:+.3f}</div>
            <div style="margin-top:8px"><span class="{fpr_cls}">{fpr_v}</span></div>
            <div style="font-size:0.75em;color:#888;margin-top:8px">Threshold ±{fpr_threshold:.2f}</div>
        </div>""", unsafe_allow_html=True)

    with c4:
        st.markdown(f"""<div class="metric-card">
            <div style="font-size:0.8em;color:#666;margin-bottom:6px">FALSE NEGATIVE RATE DIFF</div>
            <div style="font-size:2em;font-weight:700;color:#2E4057">{metrics['fnr_diff']:+.3f}</div>
            <div style="margin-top:8px"><span class="{fnr_cls}">{fnr_v}</span></div>
            <div style="font-size:0.75em;color:#888;margin-top:8px">Threshold ±{fpr_threshold:.2f}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")

    # ── Charts ────────────────────────────────────────
    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("#### Prediction Rates by Group")
        rate_data = pd.DataFrame({
            "Group": [priv_group, unpriv_group],
            "Positive Prediction Rate": [p["pos_pred"], u["pos_pred"]],
            "True Positive Rate": [p["tpr"], u["tpr"]],
            "Accuracy": [p["acc"], u["acc"]],
        })
        fig = go.Figure()
        colors = ["#2E4057", "#E85D3B"]
        metrics_to_plot = ["Positive Prediction Rate", "True Positive Rate", "Accuracy"]
        x = np.arange(len(metrics_to_plot))
        width = 0.3

        for i, (group, color) in enumerate(zip([priv_group, unpriv_group], colors)):
            row = rate_data[rate_data["Group"] == group].iloc[0]
            fig.add_trace(go.Bar(
                name=group,
                x=metrics_to_plot,
                y=[row[m] for m in metrics_to_plot],
                marker_color=color,
                text=[f"{row[m]:.1%}" for m in metrics_to_plot],
                textposition="outside"
            ))

        fig.update_layout(
            barmode="group",
            yaxis=dict(tickformat=".0%", range=[0, 1.15]),
            plot_bgcolor="white",
            paper_bgcolor="white",
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
            margin=dict(t=40, b=20),
            height=360
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_right:
        st.markdown("#### Error Rates by Group")
        fig2 = go.Figure()
        error_metrics = ["False Positive Rate", "False Negative Rate"]

        for group, color, data in [(priv_group, "#2E4057", p), (unpriv_group, "#E85D3B", u)]:
            fig2.add_trace(go.Bar(
                name=group,
                x=error_metrics,
                y=[data["fpr"], data["fnr"]],
                marker_color=color,
                text=[f"{data['fpr']:.1%}", f"{data['fnr']:.1%}"],
                textposition="outside"
            ))

        fig2.update_layout(
            barmode="group",
            yaxis=dict(tickformat=".0%", range=[0, 0.85]),
            plot_bgcolor="white",
            paper_bgcolor="white",
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
            margin=dict(t=40, b=20),
            height=360
        )
        st.plotly_chart(fig2, use_container_width=True)

    # ── Metric detail table ───────────────────────────
    st.markdown("#### Detailed Metric Comparison")
    detail_df = pd.DataFrame({
        "Metric": [
            "Sample Size",
            "Positive Prediction Rate",
            "True Positive Rate (Recall)",
            "False Positive Rate",
            "False Negative Rate",
            "Accuracy"
        ],
        priv_group: [
            f"{p['n']:,}",
            f"{p['pos_pred']:.1%}",
            f"{p['tpr']:.1%}",
            f"{p['fpr']:.1%}",
            f"{p['fnr']:.1%}",
            f"{p['acc']:.1%}"
        ],
        unpriv_group: [
            f"{u['n']:,}",
            f"{u['pos_pred']:.1%}",
            f"{u['tpr']:.1%}",
            f"{u['fpr']:.1%}",
            f"{u['fnr']:.1%}",
            f"{u['acc']:.1%}"
        ],
        "Difference": [
            "—",
            f"{metrics['dp_diff']:+.3f}",
            f"{metrics['tpr_diff']:+.3f}",
            f"{metrics['fpr_diff']:+.3f}",
            f"{metrics['fnr_diff']:+.3f}",
            f"{metrics['acc_diff']:+.3f}"
        ]
    })
    st.dataframe(detail_df, use_container_width=True, hide_index=True)

# ════════════════════════════════════════════════════════
# TAB 2: DATA OVERVIEW
# ════════════════════════════════════════════════════════
with tab2:
    st.markdown("### COMPAS Dataset Overview")
    st.markdown(
        "The COMPAS (Correctional Offender Management Profiling for Alternative Sanctions) "
        "dataset was analyzed by ProPublica in 2016 and revealed significant racial disparities "
        "in risk score predictions used in U.S. criminal sentencing decisions. "
        "This tool uses the same filtered dataset to reproduce and extend that analysis."
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Records", f"{len(df):,}")
    col2.metric("Actual Recidivism Rate", f"{df['actual'].mean():.1%}")
    col3.metric("COMPAS High Risk Rate", f"{df['predicted'].mean():.1%}")

    st.markdown("---")

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown(f"#### Distribution by {selected_attr}")
        group_counts = df[col_name].value_counts().reset_index()
        group_counts.columns = [selected_attr, "Count"]
        fig3 = px.bar(group_counts, x=selected_attr, y="Count",
                      color_discrete_sequence=["#2E4057"],
                      text="Count")
        fig3.update_layout(plot_bgcolor="white", paper_bgcolor="white",
                           margin=dict(t=20, b=20), height=320)
        fig3.update_traces(textposition="outside")
        st.plotly_chart(fig3, use_container_width=True)

    with col_b:
        st.markdown(f"#### Recidivism Rate by {selected_attr}")
        recid_by_group = df.groupby(col_name)["actual"].mean().reset_index()
        recid_by_group.columns = [selected_attr, "Recidivism Rate"]
        fig4 = px.bar(recid_by_group, x=selected_attr, y="Recidivism Rate",
                      color_discrete_sequence=["#E85D3B"],
                      text=recid_by_group["Recidivism Rate"].map("{:.1%}".format))
        fig4.update_layout(plot_bgcolor="white", paper_bgcolor="white",
                           yaxis=dict(tickformat=".0%"),
                           margin=dict(t=20, b=20), height=320)
        fig4.update_traces(textposition="outside")
        st.plotly_chart(fig4, use_container_width=True)

    st.markdown("#### Sample Records")
    display_cols = ["age", "race", "sex", "age_cat", "c_charge_degree",
                    "decile_score", "predicted", "actual"]
    st.dataframe(df[display_cols].head(50), use_container_width=True, hide_index=True)

# ════════════════════════════════════════════════════════
# TAB 3: AUDIT REPORT
# ════════════════════════════════════════════════════════
with tab3:
    st.markdown("### Formal Audit Report")
    st.markdown("This report is generated automatically and follows NIST AI RMF language for MAP, MEA, and MGO functions.")

    now = datetime.now().strftime("%B %d, %Y")

    overall_findings = []
    if abs(metrics["dp_diff"]) > dp_threshold:
        overall_findings.append(f"Demographic parity violation ({metrics['dp_diff']:+.3f})")
    if metrics["di_ratio"] and not (0.8 <= metrics["di_ratio"] <= 1.25):
        overall_findings.append(f"Disparate impact ratio outside acceptable range ({metrics['di_ratio']:.3f})")
    if abs(metrics["fpr_diff"]) > fpr_threshold:
        overall_findings.append(f"False positive rate disparity ({metrics['fpr_diff']:+.3f})")
    if abs(metrics["fnr_diff"]) > fpr_threshold:
        overall_findings.append(f"False negative rate disparity ({metrics['fnr_diff']:+.3f})")

    overall = "SIGNIFICANT BIAS DETECTED" if overall_findings else "NO SIGNIFICANT BIAS DETECTED"

    report_text = f"""
AI BIAS AUDIT REPORT
{'='*60}
Date:              {now}
Auditor:           AI Bias Audit Tool v1.0
Dataset:           COMPAS Recidivism Risk Scores (ProPublica, 2016)
Model Audited:     COMPAS Decile Score (Threshold ≥ 5 = High Risk)
Protected Attr.:   {selected_attr}
Privileged Group:  {priv_group} (n={p['n']:,})
Reference Group:   {unpriv_group} (n={u['n']:,})

OVERALL FINDING: {overall}
{'='*60}

NIST AI RMF ALIGNMENT
─────────────────────
MAP Function (Context): The COMPAS algorithm produces recidivism
  risk scores used in criminal justice sentencing decisions.
  Errors carry severe consequences including wrongful detention.

MEA Function (Measurement):
  Demographic Parity Difference:    {metrics['dp_diff']:+.6f}
    {unpriv_group} positive pred. rate: {u['pos_pred']:.1%}
    {priv_group} positive pred. rate:   {p['pos_pred']:.1%}
    Status: {dp_v} (threshold ±{dp_threshold:.2f})

  Disparate Impact Ratio:           {f"{metrics['di_ratio']:.6f}" if metrics['di_ratio'] else "N/A"}
    Status: {di_v} (threshold 0.80 – 1.25)

  False Positive Rate Difference:   {metrics['fpr_diff']:+.6f}
    {unpriv_group} FPR: {u['fpr']:.1%} — {priv_group} FPR: {p['fpr']:.1%}
    Status: {fpr_v} (threshold ±{fpr_threshold:.2f})

  False Negative Rate Difference:   {metrics['fnr_diff']:+.6f}
    {unpriv_group} FNR: {u['fnr']:.1%} — {priv_group} FNR: {p['fnr']:.1%}
    Status: {fnr_v} (threshold ±{fpr_threshold:.2f})

  Accuracy Difference:              {metrics['acc_diff']:+.6f}
    {unpriv_group} accuracy: {u['acc']:.1%} — {priv_group} accuracy: {p['acc']:.1%}

MGO Function (Governance):
  The following issues require remediation or escalation:
"""

    if overall_findings:
        for f in overall_findings:
            report_text += f"    • {f}\n"
    else:
        report_text += "    • No violations detected at current thresholds.\n"

    report_text += f"""
INTERPRETATION
──────────────
A positive difference indicates the {unpriv_group} group receives
less favorable outcomes. A false positive in this context means
an individual who would NOT have recidivated was incorrectly
flagged as high risk — resulting in unjust detention or harsher
sentencing.

RECOMMENDED ACTIONS
───────────────────
1. Review training data for historical bias encoding
2. Apply fairness constraints (e.g., equalized odds post-processing)
3. Conduct ongoing monitoring per NIST AI RMF MANAGE function
4. Engage affected communities in model review process
5. Document audit trail for regulatory compliance

DISCLAIMER
──────────
This audit is a quantitative fairness assessment and does not
constitute legal advice. Thresholds are configurable and should
be set in consultation with domain experts and affected stakeholders.
{'='*60}
    """

    st.markdown(f'<div class="report-box">{report_text}</div>', unsafe_allow_html=True)

    st.download_button(
        label="⬇️ Download Report (.txt)",
        data=report_text,
        file_name=f"bias_audit_{selected_attr.lower().replace(' ','_')}_{datetime.now().strftime('%Y%m%d')}.txt",
        mime="text/plain"
    )
