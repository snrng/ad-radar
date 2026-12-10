"""Repair an ads.csv written by collector versions before 2026-12-08.

Those versions read inactive cards wrongly: the run dates ("13 Oct 2026 -
25 Nov 2026") ended up in ad_text or headline, UI text ("Open Drop-down")
became the headline, the Play Store link caption became the copy, and lines
containing emoji were dropped. This re-derives what it can from the saved
fields. It cannot bring back copy that was never saved: run the collector
with --refresh for that (screenshots are reused, so it is quick).

  python -m adradar.collector.repair data/raw/<run>/ads.csv
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from adradar.collector.ad_library_bot import (CSV_FIELDS, URL_RE, is_ui_or_meta, load_config, parse_run_dates)
from adradar.textio import CSV_WRITE_ENCODING, text_buffer

TEXT_FIELDS = ("ad_text", "headline", "description")


def repair_rows(rows: list[dict], started_pattern: str) -> tuple[list[dict], dict]:
    stats = {"rows": len(rows), "dates_recovered": 0, "fields_cleared": 0, "still_no_launch_date": 0}
    for r in rows:
        blob = "\n".join(r.get(k) or "" for k in TEXT_FIELDS + ("card_text",))
        if not r.get("launch_date"):
            launch, end = parse_run_dates(blob, started_pattern)
            if launch:
                r["launch_date"] = launch
                r["end_date"] = r.get("end_date") or (end or "")
                stats["dates_recovered"] += 1
        for k in TEXT_FIELDS:
            v = (r.get(k) or "").strip()
            if v and is_ui_or_meta(v, r.get("advertiser")):
                if URL_RE.search(v) and not r.get("landing_page_url"):
                    r["landing_page_url"] = v.lower()
                r[k] = ""
                stats["fields_cleared"] += 1
        if not r.get("ad_text") and r.get("headline"):
            pass  # keep the headline as the only copy; do not invent body text
        if not r.get("launch_date"):
            stats["still_no_launch_date"] += 1
    return rows, stats


def main():
    p = argparse.ArgumentParser(description="Repair an ads.csv from an older collector version")
    p.add_argument("csv")
    a = p.parse_args()
    path = Path(a.csv)
    rows = list(csv.DictReader(text_buffer(path)))
    rows, stats = repair_rows(rows, load_config()["started_regex"])
    backup = path.with_name(path.stem + "_before_repair.csv")
    if not backup.exists():
        backup.write_text(path.read_text(encoding="utf-8-sig"), encoding=CSV_WRITE_ENCODING, newline="")
    fields = CSV_FIELDS + [k for k in rows[0] if k not in CSV_FIELDS] if rows else CSV_FIELDS
    with path.open("w", newline="", encoding=CSV_WRITE_ENCODING) as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"{stats['rows']} rows: launch dates recovered for {stats['dates_recovered']}, "
          f"{stats['fields_cleared']} UI / date / link texts removed from the copy fields, "
          f"{stats['still_no_launch_date']} still without a launch date. Backup: {backup.name}")
    if stats["still_no_launch_date"]:
        print("To recover the rest (and copy lost to the old parser), re-read the cards: run the collector again "
              "with the same --run-id plus --refresh. Screenshots are reused.")


if __name__ == "__main__":
    main()
