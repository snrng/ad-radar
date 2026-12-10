"""AdRadar Streamlit UI.  Run:  streamlit run app/streamlit_app.py"""
from __future__ import annotations

import io
import sys
import json
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st
import streamlit.components.v1 as components

from adradar.report.charts import build_figures
from adradar.processing.ingest import ads_to_frame, rows_from_file, validate_rows
from adradar.llm import active_provider, available_providers, llm_available, model_for, set_provider
from adradar.pipeline import apply_ice_overrides, enriched_ads_frame, experiments_frame, result_to_json, run_analysis
from adradar.report.render import render_report
from adradar.schemas import AnalysisConfig, AnalysisMode, IngestReport
from adradar.analysis.taxonomy import available_taxonomies

st.set_page_config(page_title="AdRadar", page_icon="◎", layout="wide")

st.markdown("""
<style>
[data-testid="stSidebar"] {background:#0B1020;}
[data-testid="stSidebar"] * {color:#E2E8F0;}
[data-testid="stSidebar"] input, [data-testid="stSidebar"] textarea {color:#0F172A !important; -webkit-text-fill-color:#0F172A !important;}
.block-container {padding-top: 1.6rem;}
.adr-title {font-size: 1.6rem; font-weight: 700; margin-bottom: 0;}
.adr-sub {color:#64748B; margin-top: 0;}
.prov {display:inline-block;font-size:11px;font-weight:600;border-radius:6px;padding:1px 7px;margin-right:6px;text-transform:uppercase}
.p-observed{background:#E0F2FE;color:#0369A1}.p-calculated{background:#D1FAE5;color:#047857}.p-ai_classified{background:#EDE9FE;color:#6D28D9}
.p-inferred{background:#FEF3C7;color:#B45309}.p-hypothesis{background:#FCE7F3;color:#BE185D}
div[data-testid="stMetric"] {background:#fff;border:1px solid #E2E8F0;border-radius:12px;padding:10px 14px;}
</style>""", unsafe_allow_html=True)

MODE_LABELS = {
    AnalysisMode.COMPETITOR_COMPARISON: "Competitor comparison",
    AnalysisMode.NEW_ADS: "New ads",
}

# ---------------------------------------------------------------- data ----
with st.sidebar:
    st.markdown("### ◎ AdRadar")
    st.caption("Competitive creative intelligence")
    st.markdown("**1. Data**")
    src = st.radio("Source", ["Upload CSV / JSON", "Synthetic demo (fictional)"], label_visibility="collapsed")
    uploads = st.file_uploader("Ad dataset(s)", type=["csv", "json", "jsonl"], accept_multiple_files=True) if src.startswith("Upload") else None
    media_files = st.file_uploader("Creative media (images, videos, transcripts)",
                                   type=["png", "jpg", "jpeg", "webp", "gif", "mp4", "mov", "m4v", "webm", "txt", "srt", "vtt", "zip"],
                                   accept_multiple_files=True,
                                   help="File names must match the media_refs column. Videos are split into keyframes; audio uses a .srt/.txt with the same name or local Whisper.")
    st.download_button("Download import template", (ROOT / "data" / "template_ads.csv").read_bytes(),
                       "adradar_template.csv", "text/csv", use_container_width=True)


@st.cache_data(show_spinner=False)
def _load(files: tuple[tuple[str, bytes], ...]):
    report = IngestReport()
    ads = []
    for name, content in files:
        rows = rows_from_file(io.BytesIO(content) if not name.endswith((".json", ".jsonl")) else io.StringIO(content.decode()), filename=name)
        recs, report = validate_rows(rows, source_file=name, report=report)
        ads.extend(recs)
    return ads, report


def _media_dir(files) -> str | None:
    if not files:
        return None
    import hashlib, tempfile, zipfile
    key = hashlib.md5("".join(f.name + str(f.size) for f in files).encode()).hexdigest()[:10]
    d = Path(tempfile.gettempdir()) / f"adradar_media_{key}"
    if not d.exists():
        d.mkdir(parents=True)
        for f in files:
            if f.name.lower().endswith(".zip"):
                with zipfile.ZipFile(io.BytesIO(f.getvalue())) as z:
                    for m in z.infolist():
                        if not m.is_dir():
                            (d / Path(m.filename).name).write_bytes(z.read(m))
            else:
                (d / Path(f.name).name).write_bytes(f.getvalue())
    return str(d)


def _labels_path(f) -> str | None:
    if f is None:
        return None
    import tempfile
    p = Path(tempfile.gettempdir()) / f"adradar_labels_{f.size}_{Path(f.name).name}"
    p.write_bytes(f.getvalue())
    return str(p)


if src.startswith("Synthetic"):
    files = (("demo_synthetic_ads.csv", (ROOT / "data" / "demo_synthetic_ads.csv").read_bytes()),)
else:
    files = tuple((f.name, f.getvalue()) for f in (uploads or []))

st.markdown('<p class="adr-title">AdRadar</p><p class="adr-sub">Turn competitor ads into structured, evidence-based creative intelligence.</p>', unsafe_allow_html=True)

if not files:
    st.info("Upload one or more ad datasets (CSV or JSON) in the sidebar, or pick the synthetic demo. "
            "Use the template for manually collected Meta Ad Library ads. See README → Collecting real ads.")
    st.stop()

ads, ingest = _load(files)
if not ads:
    st.error("No valid ads in the uploaded file(s).")
    if ingest.rejections:
        st.dataframe(pd.DataFrame(ingest.rejections))
    st.stop()
df_all = ads_to_frame(ads)
if ingest.synthetic_rows:
    st.warning(f"{ingest.synthetic_rows} rows are SYNTHETIC demo data from fictional advertisers. Results illustrate the pipeline only.")
if ingest.rows_rejected:
    with st.expander(f"{ingest.rows_rejected} rows rejected by validation"):
        st.dataframe(pd.DataFrame(ingest.rejections), use_container_width=True)

# -------------------------------------------------------------- config ----
advertisers = sorted(df_all["advertiser"].unique())
dmin = (df_all["launch_date"].min() or pd.Timestamp(date.today() - timedelta(days=30))).date()
dmax = max((df_all["launch_date"].max() or pd.Timestamp(date.today())).date(),
           (df_all["observation_date"].max() if df_all["observation_date"].notna().any() else pd.Timestamp(dmin)).date())

with st.sidebar:
    st.markdown("**2. Scope**")
    competitors = st.multiselect("Competitors", advertisers, default=advertisers)
    industry = st.text_input("Industry / category", "mobile puzzle games" if "puzzle" in " ".join(advertisers).lower() or src.startswith("Synthetic") else "")
    taxes = available_taxonomies()
    tax = st.selectbox("Creative taxonomy", taxes, index=taxes.index("mobile_puzzle_games") if "game" in industry.lower() and "mobile_puzzle_games" in taxes else taxes.index("default"))
    mode = st.selectbox("Analysis mode", list(MODE_LABELS), format_func=MODE_LABELS.get)
    default_start = max(dmin, dmax - timedelta(days=29))
    period = st.date_input("Date range", (default_start, dmax), min_value=dmin - timedelta(days=365), max_value=dmax + timedelta(days=365))
    markets = sorted(df_all["market"].dropna().unique())
    market = st.selectbox("Market", ["All"] + markets)
    platforms = sorted(df_all["platform"].dropna().unique())
    platform = st.selectbox("Platform", ["All"] + platforms)
    focal = st.selectbox("Your brand (optional)", ["None"] + advertisers) if mode == AnalysisMode.COMPETITOR_COMPARISON else "None"
    max_ads = st.number_input("Max unique creatives per competitor (0 = no cap)", 0, 1000, 0)
    labels_file = st.file_uploader("Human labels (optional, CSV or JSON)", type=["csv", "json"],
                                   help="ad_id plus taxonomy columns (e.g. hook_category). Checked creatives become human_verified and replace the model's labels.")
    st.markdown("**3. AI**")
    provs = available_providers()
    have_llm = bool(provs)
    if have_llm:
        names = {"gemini": "Gemini", "claude": "Claude"}
        cur = active_provider()
        prov = st.selectbox("Model", provs, index=provs.index(cur) if cur in provs else 0,
                            format_func=lambda p: f"{names[p]} ({model_for(p)})")
        set_provider(prov)
    use_llm = st.toggle("Use AI analysis", value=have_llm, disabled=not have_llm)
    if not have_llm:
        st.caption("No GEMINI_API_KEY or ANTHROPIC_API_KEY found: the rule-based classifier will be used.")
    run = st.button("Run analysis", type="primary", use_container_width=True)

if run:
    if not (isinstance(period, tuple) and len(period) == 2):
        st.error("Choose a start and end date."); st.stop()
    try:
        cfg = AnalysisConfig(
            competitors=competitors, industry=industry or "generic", start_date=period[0], end_date=period[1],
            market=None if market == "All" else market, platform=None if platform == "All" else platform,
            mode=mode, focal_brand=None if focal == "None" else focal, taxonomy=tax, use_llm=use_llm,
            max_ads_per_competitor=max_ads or None, media_dir=_media_dir(media_files),
            labels_path=_labels_path(labels_file),
        )
    except Exception as e:  # noqa: BLE001
        st.error(f"Invalid configuration: {e}"); st.stop()
    bar = st.progress(0.0, "Starting")
    res = run_analysis(ads, cfg, ingest.model_copy(deep=True), progress=lambda m, p: bar.progress(min(p, 1.0), m))
    bar.empty()
    st.session_state["res"] = res
    st.session_state["html"] = render_report(res)

res = st.session_state.get("res")
if res is None:
    st.subheader("Dataset preview")
    c = st.columns(4)
    c[0].metric("Ads loaded", len(df_all)); c[1].metric("Advertisers", len(advertisers))
    c[2].metric("Earliest launch", str(dmin)); c[3].metric("Latest date", str(dmax))
    st.dataframe(df_all[["ad_id", "advertiser", "launch_date", "end_date", "status", "ad_format", "headline", "ad_text", "cta"]],
                 use_container_width=True, hide_index=True)
    st.caption("Configure the analysis in the sidebar and press Run analysis.")
    st.stop()

# ------------------------------------------------------------- results ----
figs = build_figures(res.tables, res.experiments)
cov = res.coverage
if res.notes:
    for n in res.notes:
        st.info(n)
routes = cov.get("creative_routes", {})
st.caption("Creative format routing: " + " · ".join(f"{k.replace('_', ' ')}: {v}" for k, v in routes.items())
           + f" · media analysed by the multimodal agent: {cov.get('with_media_analysed', 0)} ads"
           + f" · audio transcripts: {cov.get('audio_transcribed', 0)}")
k = st.columns(5)
k[0].metric("Ads analysed", cov["ads_selected"])
k[1].metric("Classified", cov["ads_classified"])
k[2].metric("Unique creatives", cov["unique_creatives"])
k[3].metric("Experiments", len(res.experiments))
n_err = sum(i.severity == "error" for i in res.issues)
k[4].metric("Verification errors", n_err, delta=f"{sum(i.severity == 'warning' for i in res.issues)} warnings", delta_color="off")

if res.coverage.get("pending_quota"):
    st.warning(f"Partial run: the model's daily quota ran out with {res.coverage['pending_quota']} creatives still to classify. "
               "Finished creatives are saved; press Run analysis again after the quota resets to continue.")
st.caption(f"Model requests this run: {res.coverage.get('llm_requests', 0)} · reused from cache: {res.coverage.get('llm_cache_hits', 0)}")
tabs = st.tabs(["Overview", "Competitors", "Creative", "Patterns", "Experiments", "Evidence & QA", "Report", "Export"])


def prov(p):
    return f'<span class="prov p-{p}">{p.replace("_", " ")}</span>'


def show_findings(fs):
    for f in fs:
        ids = f" <span style='color:#64748B;font-size:12px'>· ads: {', '.join(f.supporting_ad_ids)}</span>" if f.supporting_ad_ids else ""
        st.markdown(f"{prov(f.provenance.value)}{f.statement}{ids}", unsafe_allow_html=True)


with tabs[0]:
    st.subheader("Key findings")
    show_findings(res.intel.key_findings)
    c1, c2 = st.columns(2)
    c1.plotly_chart(figs["volume"], use_container_width=True)
    c2.plotly_chart(figs["format"], use_container_width=True)
    st.plotly_chart(figs["timeline"], use_container_width=True)
    st.dataframe(res.tables["activity"], use_container_width=True, hide_index=True)

with tabs[1]:
    for p in res.intel.competitor_profiles:
        with st.expander(p.advertiser, expanded=True):
            st.write(p.summary)
            show_findings(p.findings)
    st.plotly_chart(figs["diversity"], use_container_width=True)
    st.markdown("**Shared vs distinctive approaches**")
    show_findings(res.intel.cross_competitor_observations)
    if len(res.tables["focal_gaps"]):
        st.markdown(f"**Focal brand gaps: {res.config.focal_brand}**")
        st.dataframe(res.tables["focal_gaps"], use_container_width=True, hide_index=True)

with tabs[2]:
    for key in ("hooks", "hook_heatmap", "concepts", "themes", "emotions", "cta"):
        if key in figs:
            st.plotly_chart(figs[key], use_container_width=True)
    dim = st.selectbox("Distribution table", list(res.tables["distributions"]))
    st.dataframe(res.tables["distributions"][dim], use_container_width=True, hide_index=True)

with tabs[3]:
    st.info("One observation window: these are patterns in what competitors run now, not trends.")
    cp = res.tables["cross_patterns"]
    st.markdown("**Competitor-specific approaches** (20% or more of one advertiser's unique creatives)")
    st.dataframe(cp[cp["pattern"] == "competitor_specific"] if len(cp) else cp, use_container_width=True, hide_index=True)
    st.markdown("**Creative reuse** (ads sharing the same creative count once in metrics)")
    st.dataframe(res.tables["reuse"], use_container_width=True, hide_index=True)
    st.markdown("**Under-represented approaches in this sample**")
    st.dataframe(res.tables["underrepresented"], use_container_width=True, hide_index=True)

with tabs[4]:
    st.markdown("**Set Impact and Ease** (your call: the draft scores come from the model or rules). Confidence stays tied to the evidence.")
    ice_df = pd.DataFrame([{"exp_id": e.exp_id, "title": e.title, "impact": e.ice.impact, "confidence": e.ice.confidence,
                            "ease": e.ice.ease, "ICE": e.priority_score, "set_by": "you" if "human" in (e.impact_set_by, e.ease_set_by) else "draft"}
                           for e in res.experiments])
    edited = st.data_editor(ice_df, hide_index=True, use_container_width=True, disabled=["exp_id", "title", "confidence", "ICE", "set_by"],
                            column_config={"impact": st.column_config.NumberColumn(min_value=1, max_value=10, step=1),
                                           "ease": st.column_config.NumberColumn(min_value=1, max_value=10, step=1)}, key="ice_editor")
    if st.button("Apply scores and re-rank"):
        changed = apply_ice_overrides(res, {r["exp_id"]: {"impact": r["impact"], "ease": r["ease"]} for r in edited.to_dict("records")})
        st.session_state["html"] = render_report(res)
        st.success(f"Updated {len(changed)} scores." if changed else "No changes.")
        st.rerun()
    st.plotly_chart(build_figures(res.tables, res.experiments)["ice"], use_container_width=True)
    for i, e in enumerate(res.experiments, 1):
        with st.expander(f"#{i} · ICE {e.priority_score} · {e.title}", expanded=i <= 2):
            st.markdown(f"{prov('hypothesis')}**{e.hypothesis}**", unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            c1.markdown(f"**Control:** {e.control_variant}\n\n**Treatment:** {e.treatment_variant}\n\n**Variable:** {e.variable_tested}\n\n**Audience hypothesis:** {e.target_audience_hypothesis}")
            c2.markdown(f"**Primary KPI:** {e.primary_kpi}\n\n**Secondary:** {e.secondary_kpi}\n\n**Guardrail:** {e.guardrail_metric}\n\n**Expected learning:** {e.expected_learning}")
            st.markdown("**Supporting observations**\n" + "\n".join(f"- {o}" for o in e.supporting_observations))
            st.caption(f"Evidence ads: {', '.join(e.supporting_ad_ids) or 'none'}")
            st.markdown(f"**ICE** Impact {e.ice.impact} ({e.ice.impact_why}) · Confidence {e.ice.confidence} ({e.ice.confidence_why}) · Ease {e.ice.ease} ({e.ice.ease_why})")
            st.markdown(f"**Assumptions:** {'; '.join(e.assumptions)}  \n**Risks:** {'; '.join(e.risks)}")

with tabs[5]:
    st.markdown("**Limitations**")
    for l in res.limitations:
        st.markdown(f"- {l}")
    st.markdown("**Verification issues**")
    if res.issues:
        st.dataframe(pd.DataFrame([i.model_dump() for i in res.issues]), use_container_width=True, hide_index=True)
    else:
        st.success("No unsupported claims, phantom ad ids, mismatched percentages or performance claims detected.")
    if res.corrections:
        st.markdown("**Automatic corrections**")
        for c in res.corrections:
            st.markdown(f"- {c}")
    st.markdown("**Per-ad classifications**")
    st.dataframe(enriched_ads_frame(res), use_container_width=True, hide_index=True)

with tabs[6]:
    components.html(st.session_state["html"], height=1400, scrolling=True)

with tabs[7]:
    st.download_button("HTML report", st.session_state["html"], "adradar_report.html", "text/html")
    st.download_button("Enriched ads (CSV)", enriched_ads_frame(res).to_csv(index=False).encode("utf-8-sig"), "ads_enriched.csv", "text/csv")
    st.download_button("Experiment backlog (CSV)", experiments_frame(res).to_csv(index=False).encode("utf-8-sig"), "experiment_backlog.csv", "text/csv")
    st.download_button("Full analysis (JSON)", json.dumps(result_to_json(res), indent=2, default=str), "analysis.json", "application/json")
