"""Reporting Agent: renders the HTML competitive intelligence report."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from jinja2 import Environment, FileSystemLoader, select_autoescape

from adradar.report.charts import build_figures
from adradar.metrics.tables import ALL, NON_INFORMATIVE
from adradar.pipeline import AnalysisResult

TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"

PROV_LABEL = {
    "observed": "Observed", "calculated": "Calculated", "ai_classified": "AI-classified",
    "inferred": "Inferred", "hypothesis": "Hypothesis", "verified_outcome": "Verified outcome",
}


def _fig_html(figs: dict, inline_js: bool = True) -> dict[str, str]:
    """inline_js=True embeds plotly.js once (~4.5 MB) so the report works offline
    and in sandboxed viewers; False loads it from the Plotly CDN."""
    out, first = {}, True
    for k, f in figs.items():
        js = (True if inline_js else "cdn") if first else False
        out[k] = f.to_html(full_html=False, include_plotlyjs=js,
                           config={"displaylogo": False, "responsive": True})
        first = False
    return out


def _table(df: pd.DataFrame, cols=None, rename=None, pct_cols=(), max_rows=50) -> str:
    if df is None or len(df) == 0:
        return '<p class="muted">No data.</p>'
    d = df[cols] if cols else df
    d = d.head(max_rows).copy()
    for c in pct_cols:
        if c in d:
            d[c] = (d[c] * 100).round(0).astype("Int64").astype(str) + "%"
    if rename:
        d = d.rename(columns=rename)
    d.columns = [str(c).replace("_", " ").capitalize() if c == c.lower() else c for c in d.columns]
    return d.to_html(index=False, classes="tbl", border=0, na_rep="–", escape=True)


def _examples(frame: pd.DataFrame, media: dict | None = None, per_adv: int = 2) -> list[dict]:
    sub = frame[frame["classified"]].copy()
    if sub.empty:
        return []
    sub = sub.sort_values(["advertiser", "is_variant", "confidence"], ascending=[True, True, False])
    out = []
    for adv, g in sub.groupby("advertiser"):
        for r in g.head(per_adv).itertuples():
            out.append({
                "ad_id": r.ad_id, "advertiser": adv, "url": r.ad_url if isinstance(r.ad_url, str) else None,
                "format": r.ad_format if isinstance(r.ad_format, str) else "not observed",
                "headline": r.headline if isinstance(r.headline, str) else "",
                "text": (r.ad_text[:220] + ("…" if len(r.ad_text) > 220 else "")) if isinstance(r.ad_text, str) else "",
                "hook": r.hook_category, "concept": r.creative_concept, "emotion": r.emotional_appeal,
                "opening": r.opening_hook, "inputs": ", ".join(r.analysis_inputs or []) or "none",
                "launch": r.launch_date.date().isoformat() if pd.notna(r.launch_date) else "unknown",
                "synthetic": bool(r.is_synthetic),
                "variants": int(getattr(r, "variant_count", 1) or 1),
                "source": str(getattr(r, "evidence_source", "") or ""),
                "frames": _evidence(media, r.ad_id),
            })
    return out


def _evidence(media: dict | None, ad_id: str) -> list[dict]:
    """Low-res evidence frames (data URIs) so readers can check the labels."""
    b = (media or {}).get(ad_id)
    if not b or not b.has_visuals:
        return []
    out = []
    for f in b.evidence_frames(4):
        try:
            out.append({"src": "data:image/jpeg;base64," + f.thumbnail_b64(), "label": f"{f.t:g}s" if f.t is not None else f.label})
        except Exception:  # noqa: BLE001 - a broken frame should not break the report
            continue
    return out


def render_report(res: AnalysisResult, inline_js: bool = True) -> str:
    env = Environment(loader=FileSystemLoader(TEMPLATE_DIR), autoescape=select_autoescape(["html", "j2"]))
    env.filters["pct"] = lambda x: f"{x * 100:.0f}%" if x is not None else "–"
    figs = _fig_html(build_figures(res.tables, res.experiments), inline_js)
    t = res.tables
    act = t["activity"]
    tables_html = {
        "activity": _table(act, rename={"advertiser": "Advertiser", "ads_observed": "Ads", "new_in_period": "New in window",
                                         "active_verified": "Verified active", "active_unverifiable": "Active unverifiable",
                                         "unique_creatives": "Unique creatives", "variants": "Variants", "classified": "Classified",
                                         "median_observed_duration_days": "Median observed days", "languages": "Languages", "markets": "Markets"}),
        "diversity": _table(t["diversity"], pct_cols=(), rename={"advertiser": "Advertiser"}),
        "cross": _table(t["cross_patterns"][t["cross_patterns"]["pattern"] != "minor"] if len(t["cross_patterns"]) else t["cross_patterns"],
                        cols=["dimension", "value", "pattern", "advertisers_prominent", "prominent_in", "total_ads", "overall_share"],
                        pct_cols=("overall_share",)),
        "under": _table(t["underrepresented"], pct_cols=("share",)),
        "specific": _table(t["cross_patterns"][t["cross_patterns"]["pattern"] == "competitor_specific"] if len(t["cross_patterns"]) else t["cross_patterns"],
                           cols=["dimension", "value", "prominent_in", "total_ads", "overall_share"], pct_cols=("overall_share",)),
        "reuse": _table(t.get("reuse")),
        "focal": _table(t["focal_gaps"], pct_cols=("competitor_share",)) if len(t["focal_gaps"]) else None,
        "unknown": _table(pd.DataFrame([{"dimension": k, "unknown_rate": v} for k, v in t["unknown_rates"].items()]), pct_cols=("unknown_rate",)),
    }
    ads_cols = ["ad_id", "advertiser", "launch_date", "ad_format", "headline", "hook_category", "creative_concept",
                "emotional_appeal", "offer_type", "cta", "creative_route", "variant_count", "evidence_source", "confidence", "classification_method", "ad_url"]
    ad_tbl = res.frame[[c for c in ads_cols if c in res.frame]].copy()
    if "launch_date" in ad_tbl:
        ad_tbl["launch_date"] = ad_tbl["launch_date"].dt.date
    tables_html["ads"] = _table(ad_tbl, max_rows=500)

    sev_order = {"error": 0, "warning": 1, "info": 2}
    issues = sorted(res.issues, key=lambda i: sev_order.get(i.severity, 3))
    html = env.get_template("report.html.j2").render(
        r=res, cfg=res.config, cov=res.coverage, figs=figs, T=tables_html, prov=PROV_LABEL,
        examples=_examples(res.frame, res.media), experiments=res.experiments, issues=issues,
        n_errors=sum(i.severity == "error" for i in issues), n_warnings=sum(i.severity == "warning" for i in issues),
    )
    return html
