"""Automated ad collection (workflow steps: Competitors + Date Range -> Ad
Collection -> Extract Metadata).

Uses the official Meta Ad Library API. Writes an AdRadar-ready CSV that
run_analysis.py / the app can load directly.

Example:
  export META_ACCESS_TOKEN=...
  python collect_ads.py --competitors "Royal Match" "Toon Blast" --countries GB DE \
      --start 2026-11-01 --end 2026-11-30 --per-competitor 30 --out data/collected_2026-11.csv

Competitors can be page names (searched as search_terms and filtered to an
exact page-name match) or numeric page ids (``page:123456``), which is more
reliable. Commercial ads are available through the API for EU / UK reach.
"""
from __future__ import annotations

import argparse
import csv
from datetime import date
from pathlib import Path

from adradar.collector.meta_ad_library import fetch_ads, to_record


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--competitors", nargs="+", required=True)
    p.add_argument("--countries", nargs="+", default=["GB"])
    p.add_argument("--start", type=date.fromisoformat, required=True)
    p.add_argument("--end", type=date.fromisoformat, required=True)
    p.add_argument("--per-competitor", type=int, default=30)
    p.add_argument("--out", default="data/collected_ads.csv")
    a = p.parse_args()

    today = date.today()
    rows = []
    for comp in a.competitors:
        if comp.startswith("page:"):
            raw = fetch_ads(page_ids=[comp[5:]], countries=a.countries, start=a.start, end=a.end, limit=a.per_competitor)
            keep = list(raw)
        else:
            raw = fetch_ads(search_terms=comp, countries=a.countries, start=a.start, end=a.end, limit=a.per_competitor * 5)
            keep = [r for r in raw if (r.get("page_name") or "").strip().lower() == comp.strip().lower()][: a.per_competitor]
        print(f"{comp}: {len(keep)} ads")
        for r in keep:
            rec = to_record(r, market="|".join(a.countries), observed=today)
            rows.append(rec.model_dump(mode="json", exclude={"manual_labels", "extra"}))
    if not rows:
        print("No ads collected.")
        return
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            r["media_refs"] = "|".join(r["media_refs"])
            w.writerow(r)
    print(f"Wrote {len(rows)} ads to {out}. Media files are not downloaded by the API; "
          "add images/videos to a media folder and list them in media_refs for multimodal analysis.")


if __name__ == "__main__":
    main()
