"""Orchestrates the AdRadar workflow:

collect/import -> metadata -> dedupe (same video = one creative) -> format
routing + frames -> multimodal classification -> human labels -> Pandas
metrics -> intelligence -> growth experiments -> verification -> report.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

import pandas as pd

from adradar import __version__
from adradar.analysis.classify import RuleClassifier, classify_all, get_classifier
from adradar.analysis.media import MediaBundle, prepare_media
from adradar.processing.ingest import ads_to_frame
from adradar.insights.growth import (GrowthOutput, IntelOutput, build_evidence_pack, llm_growth, llm_intelligence,
                       rule_growth, rule_intelligence)
from adradar.llm import STATS as LLM_STATS, current_model, llm_available, quota_message
from adradar.metrics.tables import (activity_by_competitor, build_analysis_frame, creative_diversity, cross_competitor_patterns,
                      distribution, focal_gaps, launches_over_time, metadata_distribution, underrepresented, unknown_rate)
from adradar.analysis.human_labels import apply_human_labels, load_labels
from adradar.processing.clean import (merge_visual_groups, representatives, assign_creative_groups, cap_per_competitor, filter_scope, flag_period,
                         remove_exact_duplicates, select_for_mode)
from adradar.schemas import (AdRecord, AnalysisConfig, AnalysisMode, CreativeAnalysis, Experiment, IngestReport,
                      RunMeta, VerificationIssue)
from adradar.analysis.taxonomy import load_taxonomy
from adradar.textio import text_buffer
from adradar.insights.verify import llm_overclaim_review, verify

ANALYSIS_DIMS = ["hook_category", "creative_concept", "emotional_appeal", "messaging_themes",
                 "persuasion_techniques", "offer_type", "visual_style", "narrative_structure"]


@dataclass
class AnalysisResult:
    config: AnalysisConfig
    meta: RunMeta
    ingest: IngestReport
    frame: pd.DataFrame                  # one row per unique creative (metrics unit)
    comparison_frame: Optional[pd.DataFrame]
    analyses: list[CreativeAnalysis]
    classification_failures: list[dict]
    tables: dict[str, Any]
    intel: IntelOutput
    growth: GrowthOutput
    issues: list[VerificationIssue]
    corrections: list[str]
    coverage: dict[str, Any]
    limitations: list[str]
    notes: list[str] = field(default_factory=list)
    ads_frame: Optional[pd.DataFrame] = None  # every selected ad, labels propagated from its creative
    media: dict = field(default_factory=dict)

    @property
    def experiments(self) -> list[Experiment]:
        return sorted(self.growth.experiments, key=lambda e: -e.priority_score)


def _rename_cmp(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop(columns=["is_new", "active_state"]).rename(columns={"cmp_is_new": "is_new", "cmp_active_state": "active_state"})
    return df


def run_analysis(ads: list[AdRecord], cfg: AnalysisConfig, ingest: Optional[IngestReport] = None,
                 progress: Optional[Callable[[str, float], None]] = None, classifier=None,
                 intel_call=None, growth_call=None, review_call=None, plan_only: bool = False):
    def step(msg, pct):
        if progress:
            progress(msg, pct)

    notes: list[str] = []
    ingest = ingest or IngestReport(rows_read=len(ads), rows_valid=len(ads))
    tax = load_taxonomy(cfg.taxonomy)
    dims = [d for d in ANALYSIS_DIMS if d in tax.dimensions] + [d for d in tax.dimensions if d not in ANALYSIS_DIMS]

    # ---- extract metadata / processing --------------------------------
    step("Normalising and de-duplicating", 0.03)
    df = ads_to_frame(ads)
    df, n_dups = remove_exact_duplicates(df)
    ingest.exact_duplicates_removed = n_dups
    df = assign_creative_groups(df)
    in_scope = filter_scope(df, cfg.competitors, cfg.market, cfg.platform, cfg.focal_brand)
    in_scope = flag_period(in_scope, cfg.start_date, cfg.end_date)
    ad_by_id = {a.ad_id: a for a in ads}

    # ---- creative format routing + frames ------------------------------
    media: dict[str, MediaBundle] = {}
    if cfg.use_media:
        mdir = Path(cfg.media_dir) if cfg.media_dir else None
        ids = [i for i in in_scope["ad_id"] if i in ad_by_id]
        for k, ad_id in enumerate(ids, 1):
            step(f"Creative format routing and frames ({k}/{len(ids)})", 0.05 + 0.08 * k / max(len(ids), 1))
            try:
                media[ad_id] = prepare_media(ad_by_id[ad_id], mdir, transcribe=cfg.transcribe_audio)
            except Exception as e:  # noqa: BLE001
                media[ad_id] = MediaBundle(ad_id=ad_id, route="text_only", notes=[f"media processing failed: {e}"])
        # same video = one creative
        in_scope = merge_visual_groups(in_scope, media)
    ingest.creative_groups = int(in_scope["creative_group_id"].nunique()) if len(in_scope) else 0
    ingest.variants_detected = int(in_scope["is_variant"].sum()) if len(in_scope) else 0

    selected = select_for_mode(in_scope, cfg.mode.value)
    reps = representatives(selected)
    reps = cap_per_competitor(reps, cfg.max_ads_per_competitor)  # cap applies to unique creatives
    selected = selected[selected["creative_group_id"].isin(reps["creative_group_id"])]
    group_of = dict(zip(selected["ad_id"], selected["creative_group_id"]))

    # ---- multimodal AI agent -> structured creative classification -----
    todo = [ad_by_id[i] for i in reps["ad_id"] if i in ad_by_id]
    step("Creative analysis (multimodal)", 0.15)
    clf = classifier or get_classifier(tax, cfg.use_llm)
    if plan_only:
        out = plan_summary(todo, clf, media)
        out["funnel"] = selection_funnel(df, in_scope, selected, reps, cfg)
        return out
    stats0 = dict(LLM_STATS)
    if cfg.use_llm and clf.name != "llm":
        notes.append("LLM requested but no Gemini or Anthropic key found: used the rule-based text classifier (images and frames not analysed).")
    analyses, failures = classify_all(todo, clf, media=media,
                                      progress=lambda d, n: step(f"Creative analysis: {d}/{n} unique creatives", 0.15 + 0.45 * d / max(n, 1)))
    quota_failed = [f for f in failures if f["error"].startswith("QuotaExhausted")]
    if quota_failed:
        notes.append(f"PARTIAL RUN: daily model quota reached. {len(todo) - len(failures)} of {len(todo)} creatives are classified; "
                     f"{len(quota_failed)} are waiting. Run the same command again after the quota resets: finished creatives are "
                     "reused from the cache, so the run continues where it stopped.")
    other_failed = len(failures) - len(quota_failed)
    if other_failed and clf.name == "llm":
        notes.append(f"{other_failed} creatives failed classification and were left unclassified (not guessed).")
    human = load_labels(cfg.labels_path, ads)
    n_verified = apply_human_labels(analyses, human, group_of) if human else 0
    if n_verified:
        notes.append(f"{n_verified} creatives carry human-verified labels, which replace the model's labels in all metrics.")

    # ---- python quantitative analysis ----------------------------------
    step("Python quantitative analysis", 0.62)

    def _media_cols(f: pd.DataFrame) -> pd.DataFrame:
        f["creative_route"] = f["ad_id"].map(lambda i: media[i].route if i in media else "text_only")
        f["media_prepared"] = f["ad_id"].map(lambda i: bool(i in media and media[i].has_visuals))
        f["media_visuals"] = f["media_prepared"] & (f.get("classification_method") == "llm_multimodal")
        f["media_notes"] = f["ad_id"].map(lambda i: "; ".join(media[i].notes) if i in media else "")
        return f

    frame = _media_cols(build_analysis_frame(reps, analyses))          # one row per unique creative
    # every selected ad, carrying its creative's labels (for activity counts and export)
    rep_of_group = dict(zip(reps["creative_group_id"], reps["ad_id"]))
    ca_by_rep = {c.ad_id: c for c in analyses}
    per_ad = [c.model_copy(update={"ad_id": aid}) for aid, g in group_of.items()
              if (c := ca_by_rep.get(rep_of_group.get(g)))]
    ads_frame = _media_cols(build_analysis_frame(selected, per_ad))

    activity = activity_by_competitor(ads_frame) if len(ads_frame) else pd.DataFrame()
    tables: dict[str, Any] = {
        "activity": activity,
        "distributions": {d: distribution(frame, d) for d in dims},
        "unknown_rates": {d: unknown_rate(frame, d) for d in dims},
        "format_dist": metadata_distribution(frame, "ad_format"),
        "cta_dist": metadata_distribution(frame, "cta"),
        "language_dist": metadata_distribution(frame, "language"),
        "diversity": creative_diversity(frame),
        "cross_patterns": cross_competitor_patterns(frame, dims),
        "underrepresented": underrepresented(frame, tax, ["hook_category", "creative_concept", "messaging_themes", "emotional_appeal"]),
        "timeline": launches_over_time(ads_frame),
        "reuse": reps.groupby("advertiser")["variant_count"].agg(["count", "sum", "max"]).rename(
            columns={"count": "unique_creatives", "sum": "ads", "max": "max_reuse_of_one_creative"}).reset_index() if len(reps) else pd.DataFrame(),
        "focal_gaps": focal_gaps(frame, cfg.focal_brand, ["hook_category", "creative_concept", "messaging_themes", "offer_type"]),
    }
    cmp_frame = None

    # ---- intelligence --------------------------------------------------
    ctx = {"industry": cfg.industry, "market": cfg.market, "platform": cfg.platform, "focal_brand": cfg.focal_brand,
           "window": f"{cfg.start_date} to {cfg.end_date}", "mode": cfg.mode.value,
           "snapshot_note": "Single observation window: describe patterns, never trends or changes over time.",
           "min_sample_size": cfg.min_sample_size, "taxonomy": tax.name}
    use_llm_text = (cfg.use_llm and (llm_available() or intel_call is not None)) and len(frame) > 0
    if quota_failed and intel_call is None:
        # don't spend tomorrow's quota on insights over half the data; they run once classification is complete
        use_llm_text = False
        notes.append("Insights and experiments below are rule-based placeholders until every creative is classified.")
    step("Competitive intelligence agent", 0.7)
    intel = growth = None
    if use_llm_text:
        pack = build_evidence_pack(ctx, frame, tables)
        try:
            intel = llm_intelligence(pack, **({"call": intel_call} if intel_call else {}))
            step("Growth insights agent", 0.8)
            growth = llm_growth(pack, **({"call": growth_call} if growth_call else {}))
        except Exception as e:  # noqa: BLE001
            notes.append(f"LLM insight generation failed ({type(e).__name__}: {e}); used rule-based insights instead.")
            intel = growth = None
    if intel is None:
        intel = rule_intelligence(frame, tables, cfg.min_sample_size) if len(frame) else IntelOutput(key_findings=[], competitor_profiles=[], cross_competitor_observations=[])
    if growth is None:
        growth = rule_growth(frame, tables, ctx) if len(frame) else GrowthOutput(opportunities=[], experiments=[])

    for k, e in enumerate(sorted(growth.experiments, key=lambda x: -x.priority_score), 1):
        e.exp_id = e.exp_id or f"E{k}"

    # ---- verification --------------------------------------------------
    step("Verification agent", 0.9)
    all_findings = ([(f"key finding {i}", f) for i, f in enumerate(intel.key_findings, 1)]
                    + [(f"cross-competitor {i}", f) for i, f in enumerate(intel.cross_competitor_observations, 1)]
                    + [(f"opportunity {i}", f) for i, f in enumerate(growth.opportunities, 1)]
                    + [(f"profile {p.advertiser} #{i}", f) for p in intel.competitor_profiles for i, f in enumerate(p.findings, 1)])
    issues, corrections = verify(all_findings, growth.experiments, ads_frame, tables)
    if use_llm_text:
        step("Verification agent: overclaim review", 0.94)
        try:
            issues += llm_overclaim_review(all_findings, growth.experiments, pack,
                                           **({"call": review_call} if review_call else {}))
        except Exception as e:  # noqa: BLE001
            notes.append(f"LLM overclaim review failed ({type(e).__name__}); only deterministic checks ran.")
            if type(e).__name__ == "QuotaExhausted":
                quota_failed = quota_failed or [{"ad_id": "-", "error": "QuotaExhausted: overclaim review"}]

    # ---- coverage & limitations ---------------------------------------
    coverage = {
        "ads_in_dataset": int(len(df)),
        "ads_in_scope": int(len(in_scope)),
        "ads_selected": int(len(ads_frame)),
        "unique_creatives": int(len(frame)),
        "ads_classified": int(frame["classified"].sum()) if len(frame) else 0,
        "human_verified": n_verified,
        "competitors": sorted(frame["advertiser"].unique().tolist()) if len(frame) else [],
        "requested_competitors_missing": sorted({c for c in cfg.competitors if c.lower() not in {a.lower() for a in in_scope["advertiser"]}}),
        "with_visual_notes": int(frame[["visual_notes", "first_3s_notes", "transcript"]].notna().any(axis=1).sum()) if len(frame) else 0,
        "with_media_analysed": int(frame["media_visuals"].sum()) if len(frame) else 0,
        "with_media_prepared": int(frame["media_prepared"].sum()) if len(frame) else 0,
        "creative_routes": frame["creative_route"].value_counts().to_dict() if len(frame) else {},
        "audio_transcribed": sum(1 for i in frame["ad_id"] if i in media and media[i].audio_transcript) if len(frame) else 0,
        "audio_not_captured": sum(1 for i in frame["ad_id"] if i in media and media[i].audio_source == "not_captured") if len(frame) else 0,
        "media_problems": int((frame["media_notes"] != "").sum()) if len(frame) else 0,
        "video_ads_without_observation": int(((frame["media_type"] == "video") & ~frame["media_visuals"] & frame[["visual_notes", "first_3s_notes", "transcript"]].isna().all(axis=1)).sum()) if len(frame) else 0,
        "missing_launch_date": int(frame["launch_date"].isna().sum()) if len(frame) else 0,
        "active_unverifiable": int((frame["active_state"] == "unverifiable").sum()) if len(frame) else 0,
        "llm_requests": LLM_STATS["api_calls"] - stats0["api_calls"],
        "llm_cache_hits": LLM_STATS["cache_hits"] - stats0["cache_hits"],
        "pending_quota": len(quota_failed),
        "synthetic_rows": int(ads_frame["is_synthetic"].sum()) if len(ads_frame) else 0,
        "sources": ads_frame["source"].value_counts().to_dict() if len(ads_frame) else {},
        "collection_dates": [str(frame["collected_at"].min().date()) if len(frame) and frame["collected_at"].notna().any() else None,
                             str(frame["collected_at"].max().date()) if len(frame) and frame["collected_at"].notna().any() else None],
    }
    limitations = build_limitations(cfg, coverage, tables, notes, clf.name)
    meta = RunMeta(run_at=datetime.now(), adradar_version=__version__,
                   llm_model=current_model() if clf.name == "llm" or use_llm_text else None,
                   classification_method=clf.name, taxonomy=tax.name, taxonomy_version=tax.version)
    step("Done", 1.0)
    return AnalysisResult(config=cfg, meta=meta, ingest=ingest, frame=frame, comparison_frame=cmp_frame,
                          analyses=analyses, classification_failures=failures, tables=tables, intel=intel,
                          growth=growth, issues=issues, corrections=corrections, coverage=coverage,
                          limitations=limitations, notes=notes, ads_frame=ads_frame, media=media)


def selection_funnel(df, in_scope, selected, reps, cfg) -> list[tuple[str, int, str]]:
    """Where ads drop out between the file and the creatives sent to the model."""
    rows = [("ads in file (after exact duplicates)", len(df), "")]
    rows.append(("in scope (competitors / market / platform)", len(in_scope),
                 f"market filter = {cfg.market}" if cfg.market else ""))
    if len(in_scope):
        dropped = in_scope[~in_scope.index.isin(selected.index)]
        no_launch = int(dropped["launch_date"].isna().sum())
        outside = int(dropped["launch_date"].notna().sum())
        why = [f"dropped {no_launch} without a launch date" if no_launch else "",
               (f"dropped {outside} not launched in {cfg.start_date}..{cfg.end_date}" if cfg.mode.value == "new_ads"
                else f"dropped {outside} that did not run in {cfg.start_date}..{cfg.end_date} or whose activity there is unverifiable")
               if outside else ""]
        rows.append((f"selected for mode '{cfg.mode.value}'", len(selected), "; ".join(w for w in why if w)))
        per_adv = in_scope.groupby("advertiser")["creative_group_id"].nunique().to_dict()
        rows.append(("unique creatives (after variant grouping)", len(reps),
                     "groups per advertiser before mode filter: " + ", ".join(f"{k} {v}" for k, v in per_adv.items())))
    return rows


def plan_summary(todo: list, clf, media: dict, per_day: int = 20) -> dict:
    """How many model requests a run still needs, without making any."""
    n = len(todo)
    if clf.name != "llm":
        return {"unique_creatives": n, "classifier": clf.name, "cached": 0, "to_classify": 0, "requests_needed_max": 0, "days_at_free_tier": 0}
    cached = sum(1 for a in todo if clf.is_cached(a, media.get(a.ad_id)))
    left = n - cached
    need = left + 3  # + competitive intelligence, growth experiments, overclaim review
    return {"unique_creatives": n, "classifier": clf.name, "model": clf.model, "cached": cached, "to_classify": left,
            "requests_needed_max": need, "days_at_free_tier": -(-need // per_day)}


def build_limitations(cfg, cov, tables, notes, method) -> list[str]:
    L = [
        "Ad library data shows which ads were visible, not spend, impressions, targeting or performance. Volume and longevity are activity signals, not effectiveness.",
        "Creative labels are AI or rule-based classifications and can be wrong; review the per-ad table before acting.",
        "Growth experiments are hypotheses for your own testing. ICE scores are estimates.",
    ]
    if cov["synthetic_rows"]:
        L.insert(0, f"{cov['synthetic_rows']} ads in this run are SYNTHETIC demo rows. Findings are illustrative only and say nothing about real advertisers.")
    if cov.get("creative_routes", {}).get("video"):
        L.append("Video creatives were analysed from still frames (0, 0.5, 1, 1.5, 2, 3 s plus later frames), not continuous motion; what happens between frames is not observed.")
    if cov.get("media_problems"):
        L.append(f"{cov['media_problems']} ads had media problems (file missing, frames not extracted or audio not transcribed); they fell back to text where needed.")
    if cov.get("audio_not_captured"):
        L.append(f"Audio was not captured for {cov['audio_not_captured']} video creatives (screenshots only): voiceover and music are not analysed; on-screen text is read from the frames.")
    L.append("Metrics count unique creatives: ads re-using the same video are grouped (variant_count), so one heavily repeated video counts once.")
    if cov["video_ads_without_observation"]:
        L.append(f"{cov['video_ads_without_observation']} video ads had no observation notes or transcript: their hooks were classified from copy only and visual style is unknown.")
    if cov["active_unverifiable"]:
        L.append(f"{cov['active_unverifiable']} ads launched before the window end have no end date and no in-window observation: their activity in the window is unverifiable.")
    if cov["missing_launch_date"]:
        L.append(f"{cov['missing_launch_date']} ads have no launch date.")
    if cov["requested_competitors_missing"]:
        L.append(f"No ads found for: {', '.join(cov['requested_competitors_missing'])}.")
    small = tables["activity"][(tables["activity"]["advertiser"] != "ALL") & (tables["activity"]["ads_observed"] < cfg.min_sample_size)] if len(tables["activity"]) else []
    if len(small):
        L.append(f"Small samples (< {cfg.min_sample_size} ads): {', '.join(small['advertiser'])}. Their profiles are anecdotal.")
    hi_unknown = [d for d, r in tables["unknown_rates"].items() if r >= 0.5]
    if hi_unknown:
        L.append(f"Mostly unknown labels (>= 50%) for: {', '.join(hi_unknown)}. Usually because visual content was not captured.")
    if method == "rule_based":
        L.append("Classification used the offline rule-based keyword baseline, which is less accurate than the LLM classifier"
                 + (f" and does not look at images: {cov.get('with_media_prepared', 0)} ads had media prepared that was not analysed." if cov.get("with_media_prepared") else "."))
    partial = [n for n in notes if n.startswith("PARTIAL RUN")]
    L[:0] = partial
    L.extend(n for n in notes if n not in partial)
    return L


# --------------------------------------------------------------------------
# Exports
# --------------------------------------------------------------------------
def enriched_ads_frame(res: AnalysisResult) -> pd.DataFrame:
    df = (res.ads_frame if res.ads_frame is not None else res.frame).copy()
    for c in df.columns:
        if df[c].map(lambda v: isinstance(v, list)).any():
            df[c] = df[c].map(lambda v: "|".join(map(str, v)) if isinstance(v, list) else v)
    return df


def experiments_frame(res: AnalysisResult) -> pd.DataFrame:
    rows = []
    for rank, e in enumerate(res.experiments, 1):
        d = e.model_dump(mode="json", exclude={"ice"})
        d.update({"rank": rank, "priority_score": e.priority_score, "ice_impact": e.ice.impact, "ice_impact_why": e.ice.impact_why,
                  "ice_confidence": e.ice.confidence, "ice_confidence_why": e.ice.confidence_why,
                  "ice_ease": e.ice.ease, "ice_ease_why": e.ice.ease_why})
        for k in ("supporting_observations", "supporting_ad_ids", "assumptions", "risks"):
            d[k] = " | ".join(d[k])
        rows.append(d)
    cols = ["rank", "priority_score", "title"]
    df = pd.DataFrame(rows)
    return df[cols + [c for c in df.columns if c not in cols]] if len(df) else df


def result_to_json(res: AnalysisResult) -> dict:
    def tbl(x):
        if isinstance(x, pd.DataFrame):
            return json.loads(x.to_json(orient="records", date_format="iso", default_handler=str))
        if isinstance(x, dict):
            return {k: tbl(v) for k, v in x.items()}
        return x
    return {
        "meta": res.meta.model_dump(mode="json"),
        "config": res.config.model_dump(mode="json"),
        "ingest": res.ingest.model_dump(mode="json"),
        "coverage": res.coverage,
        "limitations": res.limitations,
        "metrics": tbl(res.tables),
        "ads": tbl(enriched_ads_frame(res)),
        "classifications": [a.model_dump(mode="json") for a in res.analyses],
        "classification_failures": res.classification_failures,
        "intelligence": res.intel.model_dump(mode="json"),
        "growth": {"opportunities": [o.model_dump(mode="json") for o in res.growth.opportunities],
                   "experiments": [dict(e.model_dump(mode="json"), priority_score=e.priority_score) for e in res.experiments]},
        "verification": {"issues": [i.model_dump(mode="json") for i in res.issues], "auto_corrections": res.corrections},
    }


def export_all(res: AnalysisResult, out_dir: str | Path, report_html: Optional[str] = None) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "ads_csv": out / "ads_enriched.csv",
        "experiments_csv": out / "experiment_backlog.csv",
        "json": out / "analysis.json",
    }
    enriched_ads_frame(res).to_csv(paths["ads_csv"], index=False, encoding="utf-8-sig")
    experiments_frame(res).to_csv(paths["experiments_csv"], index=False, encoding="utf-8-sig")
    paths["json"].write_text(json.dumps(result_to_json(res), indent=2, default=str, ensure_ascii=False), encoding="utf-8")
    if report_html:
        paths["report"] = out / "report.html"
        paths["report"].write_text(report_html, encoding="utf-8")
    return paths


def apply_ice_overrides(res: AnalysisResult, overrides: dict[str, dict[str, int]]) -> list[str]:
    """Set Impact / Ease by hand: {exp_id: {"impact": 7, "ease": 4}}. Confidence
    stays evidence-based (capped by verification)."""
    changed = []
    by_id = {e.exp_id: e for e in res.growth.experiments}
    for eid, vals in overrides.items():
        e = by_id.get(eid)
        if not e:
            continue
        for k in ("impact", "ease"):
            v = vals.get(k)
            if v is None or v == "" or (isinstance(v, float) and pd.isna(v)):
                continue
            v = int(v)
            if not 1 <= v <= 10:
                raise ValueError(f"{eid} {k} must be 1-10, got {v}")
            if getattr(e.ice, k) != v:  # unchanged draft values stay "llm_draft"
                setattr(e.ice, k, v)
                setattr(e.ice, f"{k}_why", getattr(e.ice, f"{k}_why").split(" [")[0] + " [set by human reviewer]")
                setattr(e, f"{k}_set_by", "human")
                changed.append(f"{eid}.{k}={v}")
    return changed


def load_ice_overrides(path: str | Path) -> dict[str, dict[str, int]]:
    """Read an edited experiment_backlog.csv (columns exp_id, ice_impact, ice_ease)."""
    df = pd.read_csv(text_buffer(path))
    return {str(r["exp_id"]): {"impact": r.get("ice_impact"), "ease": r.get("ice_ease")} for r in df.to_dict(orient="records")}
