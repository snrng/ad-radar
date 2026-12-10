"""Command-line runner.

Example:
  python run_analysis.py data/my_ads.csv --start 2026-11-01 --end 2026-11-30 \
      --industry "mobile puzzle games" --taxonomy mobile_puzzle_games --market DE \
      --media-dir data/raw/<run>/frames --labels eval/labels.csv --out outputs/run1

After reviewing outputs/run1/experiment_backlog.csv, set your own Impact and
Ease in its ice_impact / ice_ease columns and re-run with
--ice-overrides outputs/run1/experiment_backlog.csv to re-rank.
"""
import argparse
from datetime import date

from adradar.processing.ingest import load_ads
from adradar.pipeline import apply_ice_overrides, export_all, load_ice_overrides, run_analysis
from adradar.report.render import render_report
from adradar.llm import current_model, set_provider
from adradar.schemas import AnalysisConfig


def main():
    p = argparse.ArgumentParser(description="AdRadar competitive creative analysis")
    p.add_argument("files", nargs="+", help="CSV / JSON ad datasets")
    p.add_argument("--start", required=True, type=date.fromisoformat)
    p.add_argument("--end", required=True, type=date.fromisoformat)
    p.add_argument("--competitors", nargs="*", default=[])
    p.add_argument("--industry", default="generic")
    p.add_argument("--taxonomy", default="default")
    p.add_argument("--market")
    p.add_argument("--platform")
    p.add_argument("--mode", default="competitor_comparison",
                   choices=["new_ads", "competitor_comparison"])
    p.add_argument("--focal-brand", help="your own brand, for gap analysis")
    p.add_argument("--max-ads", type=int, help="cap on unique creatives per competitor")
    p.add_argument("--labels", help="human labels (CSV/JSON): those creatives become human_verified")
    p.add_argument("--ice-overrides", help="edited experiment_backlog.csv with your ice_impact / ice_ease")
    p.add_argument("--no-llm", action="store_true", help="use the offline rule-based classifier")
    p.add_argument("--provider", choices=["gemini", "claude"],
                   help="LLM provider (default: gemini when GEMINI_API_KEY is set, else claude)")
    p.add_argument("--media-dir", help="folder with the images / videos named in media_refs")
    p.add_argument("--no-media", action="store_true", help="skip format routing and media extraction (text only)")
    p.add_argument("--no-transcribe", action="store_true", help="do not run local Whisper on video audio")
    p.add_argument("--cdn-plotly", action="store_true", help="load plotly.js from CDN (smaller report file)")
    p.add_argument("--out", default="outputs/latest")
    p.add_argument("--plan", action="store_true",
                   help="show how many model requests (and free-tier days) the run still needs, without calling the model")
    a = p.parse_args()

    if a.provider:
        set_provider(a.provider)
    ads, ingest = load_ads(*a.files)
    print(f"Loaded {ingest.rows_valid} ads ({ingest.rows_rejected} rejected)")
    for r in ingest.rejections[:10]:
        print("  rejected:", r)
    cfg = AnalysisConfig(competitors=a.competitors, industry=a.industry, taxonomy=a.taxonomy, start_date=a.start,
                         end_date=a.end, market=a.market, platform=a.platform, mode=a.mode, focal_brand=a.focal_brand,
                         labels_path=a.labels,
                         max_ads_per_competitor=a.max_ads, use_llm=not a.no_llm, media_dir=a.media_dir,
                         use_media=not a.no_media, transcribe_audio=not a.no_transcribe)
    print(f"LLM: {current_model() or 'none (rule-based)'}" if not a.no_llm else "LLM: off (rule-based)")
    if a.plan:
        p_ = run_analysis(ads, cfg, ingest, plan_only=True)
        print("\nSelection funnel:")
        for label, n, why in p_.get("funnel", []):
            print(f"  {n:5d}  {label}" + (f"   ({why})" if why else ""))
        print(f"\nUnique creatives: {p_['unique_creatives']}  (classifier: {p_.get('model') or p_['classifier']})")
        print(f"Already classified (cached): {p_['cached']}")
        print(f"Still to classify:           {p_['to_classify']}")
        print(f"Model requests needed:       up to {p_['requests_needed_max']} (incl. 3 for insights and review)")
        print(f"Days at ~20 requests/day:    {p_['days_at_free_tier']}")
        return
    res = run_analysis(ads, cfg, ingest, progress=lambda m, pct: print(f"[{pct:4.0%}] {m}"))
    if a.ice_overrides:
        changed = apply_ice_overrides(res, load_ice_overrides(a.ice_overrides))
        print(f"ICE overrides applied: {', '.join(changed) or 'none changed'}")
    for n in res.notes:
        print("NOTE:", n)
    paths = export_all(res, a.out, render_report(res, inline_js=not a.cdn_plotly))
    print(f"\nModel requests this run: {res.coverage['llm_requests']} (reused from cache: {res.coverage['llm_cache_hits']})")
    print(f"{len(res.experiments)} experiments, {len(res.issues)} verification flags")
    for k, v in paths.items():
        print(f"{k:16s} {v}")
    if res.coverage["pending_quota"]:
        print("\nPARTIAL RUN: the daily quota ran out. Run this exact command again after it resets "
              "(Google resets free-tier quotas daily, around midnight Pacific time). Check what is left with --plan.")
        raise SystemExit(3)


if __name__ == "__main__":
    main()
