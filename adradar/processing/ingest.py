"""Data collection component: import CSV / JSON into validated AdRecords.

Column names are normalised through an alias table, so exports from the Meta
Ad Library API, spreadsheets or other tools can be imported without editing.
"""
from __future__ import annotations

import io
import json
import re
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable, Optional, Union

import pandas as pd

from adradar.textio import text_buffer
from pydantic import ValidationError

from adradar.schemas import AdRecord, IngestReport

ALIASES: dict[str, str] = {
    # Meta Ad Library API names
    "id": "ad_id",
    "page_name": "advertiser",
    "ad_snapshot_url": "ad_url",
    "ad_delivery_start_time": "launch_date",
    "ad_delivery_stop_time": "end_date",
    "ad_creative_bodies": "ad_text",
    "ad_creative_link_titles": "headline",
    "ad_creative_link_descriptions": "description",
    "ad_creative_link_captions": "landing_page_url",
    "languages": "language",
    # common spreadsheet names
    "library_id": "ad_id",
    "ad_library_id": "ad_id",
    "advertiser_name": "advertiser",
    "brand_name": "brand",
    "product": "brand",
    "url": "ad_url",
    "start_date": "launch_date",
    "started_running": "launch_date",
    "stop_date": "end_date",
    "observed_status": "status",
    "observed_at": "observation_date",
    "country": "market",
    "target_market": "market",
    "format": "ad_format",
    "body": "ad_text",
    "primary_text": "ad_text",
    "title": "headline",
    "call_to_action": "cta",
    "landing_page": "landing_page_url",
    "media": "media_refs",
    "media_references": "media_refs",
    "video_duration": "video_duration_s",
    "first_three_seconds": "first_3s_notes",
    "first_3_seconds": "first_3s_notes",
    "first_3s": "first_3s_notes",
    # research-sheet style headers (parenthetical hints are stripped first)
    "game": "advertiser",
    "app": "advertiser",
    "activity": "status",
    "date_collected": "observation_date",
    "collection_date": "observation_date",
    "length": "video_duration_s",
    "length_sec": "video_duration_s",
    "landing_link": "landing_page_url",
    "on_screen_text": "transcript",
    "voiceover": "transcript",
    "visual_description": "visual_notes",
}

# Columns that hold human labels -> stored in manual_labels (evaluation only)
LABEL_COLUMNS = {
    "hook_type": "hook_category",
    "manual_hook_category": "hook_category",
    "re_tag": "hook_category_retag",
    "retag": "hook_category_retag",
    "manual_creative_concept": "creative_concept",
    "manual_emotional_appeal": "emotional_appeal",
}
# Observation columns folded into visual_notes with their label
NOTE_COLUMNS = {"gameplay_shown": "Gameplay shown", "notes": "Notes", "visual_style_notes": "Visual"}
# Columns derived by AdRadar itself, ignored on import
DERIVED_COLUMNS = {"days_running"}
# "headline | body" combined copy columns
COMBINED_COPY_COLUMNS = {"ad_copy", "copy"}

# Free-text hook names people commonly use -> taxonomy values
HOOK_SYNONYMS = {
    "fail": "near_failure", "failure": "near_failure", "near_fail": "near_failure", "fail_bait": "near_failure",
    "satisfying": "satisfying_demo", "asmr": "satisfying_demo", "ugc": "ugc_style", "problem_solution": "problem_solution",
    "problem/solution": "problem_solution", "demo": "product_demo", "gameplay": "level_showcase", "story": "storytelling",
    "offer": "offer_led", "promo": "offer_led", "fake_gameplay": "fake_gameplay_puzzle", "fake_ad": "fake_gameplay_puzzle",
    "pin_pull": "fake_gameplay_puzzle", "rescue": "fake_gameplay_puzzle", "before/after": "before_after",
}

DATE_FIELDS = ("launch_date", "end_date", "observation_date", "collected_at")
LIST_SEP = "|"


def _slug(c: str) -> str:
    c = re.sub(r"\(.*?\)", " ", str(c))           # drop hints like "(Active / Inactive)"
    c = re.sub(r"[^0-9a-zA-Z]+", "_", c.strip().lower())
    return c.strip("_")


def _norm_col(c: str) -> str:
    c = _slug(c)
    return ALIASES.get(c, c)


def normalize_label(v: str) -> str:
    s = str(v).strip().lower()
    if s in HOOK_SYNONYMS:
        return HOOK_SYNONYMS[s]
    s = re.sub(r"[^0-9a-z/]+", "_", s).strip("_")
    return HOOK_SYNONYMS.get(s, s)


def _parse_date(v: Any) -> Optional[date]:
    if v is None or (isinstance(v, float) and pd.isna(v)) or (isinstance(v, str) and not v.strip()):
        return None
    if isinstance(v, datetime):
        return v.date()
    if isinstance(v, date):
        return v
    ts = pd.to_datetime(str(v).strip(), errors="coerce", utc=False)
    if pd.isna(ts):
        raise ValueError(f"unparseable date: {v!r}")
    return ts.date()


def _clean_value(k: str, v: Any) -> Any:
    if isinstance(v, float) and pd.isna(v):
        return None
    if isinstance(v, str):
        v = v.strip()
        if v.lower() in {"", "nan", "none", "null", "n/a", "na", "unknown"}:
            return None
    if k in DATE_FIELDS:
        return _parse_date(v)
    if k == "media_refs":
        if v is None:
            return []
        if isinstance(v, list):
            return [str(x) for x in v]
        return [s.strip() for s in str(v).split(LIST_SEP) if s.strip()]
    if k in ("ad_text", "headline", "description", "language") and isinstance(v, list):
        # Meta API returns lists of creative bodies; keep all variants.
        return " || ".join(str(x) for x in v) if v else None
    if k == "is_synthetic":
        return str(v).strip().lower() in {"1", "true", "yes", "y"} if v is not None else False
    if k == "status" and v is not None:
        s = str(v).lower()
        return "active" if s.startswith("act") else "inactive" if s.startswith("inact") else "unknown"
    if k in ("ad_id",) and v is not None:
        return str(int(v)) if isinstance(v, float) and v.is_integer() else str(v)
    return v


def rows_from_file(path_or_buffer: Union[str, Path, io.IOBase], filename: Optional[str] = None) -> list[dict]:
    name = filename or str(path_or_buffer)
    if name.lower().endswith(".json") or name.lower().endswith(".jsonl"):
        raw = text_buffer(path_or_buffer).getvalue()
        if name.lower().endswith(".jsonl"):
            data = [json.loads(l) for l in raw.splitlines() if l.strip()]
        else:
            data = json.loads(raw)
            if isinstance(data, dict):
                data = data.get("data") or data.get("ads") or [data]
        return list(data)
    df = pd.read_csv(text_buffer(path_or_buffer), dtype=str, keep_default_na=False)
    return df.to_dict(orient="records")


def validate_rows(rows: Iterable[dict], source_file: Optional[str] = None,
                  report: Optional[IngestReport] = None) -> tuple[list[AdRecord], IngestReport]:
    report = report or IngestReport()
    out: list[AdRecord] = []
    known = set(AdRecord.model_fields)
    for i, row in enumerate(rows, start=1):
        report.rows_read += 1
        rec: dict[str, Any] = {}
        try:
            labels: dict[str, str] = {}
            extra: dict[str, str] = {}
            notes: list[str] = []
            for k, v in row.items():
                slug = _slug(k)
                nk = ALIASES.get(slug, slug)
                blank = v is None or (isinstance(v, float) and pd.isna(v)) or (isinstance(v, str) and not v.strip())
                if slug in LABEL_COLUMNS:
                    if not blank:
                        labels[LABEL_COLUMNS[slug]] = normalize_label(v)
                    continue
                if slug in NOTE_COLUMNS:
                    if not blank:
                        notes.append(f"{NOTE_COLUMNS[slug]}: {str(v).strip()}")
                    continue
                if slug in COMBINED_COPY_COLUMNS:
                    if not blank:
                        head, sep, body = str(v).partition("|")
                        if sep:
                            rec.setdefault("headline", head.strip() or None)
                            rec.setdefault("ad_text", body.strip() or None)
                        else:
                            rec.setdefault("ad_text", head.strip())
                    continue
                if slug in DERIVED_COLUMNS:
                    continue
                if nk not in known:
                    if not blank:
                        extra[str(k)] = str(v)
                    continue
                cv = _clean_value(nk, v)
                if cv is not None:
                    rec[nk] = cv
            rec = {k: v for k, v in rec.items() if v is not None}
            if notes:
                rec["visual_notes"] = " ".join(filter(None, [rec.get("visual_notes"), *notes]))
            if "video_duration_s" in rec:
                try:
                    rec["video_duration_s"] = float(str(rec["video_duration_s"]).replace("s", "").strip())
                except ValueError:
                    extra["video_duration_raw"] = str(rec.pop("video_duration_s"))
            if rec.get("video_duration_s") and "media_type" not in rec:
                rec["media_type"] = "video"
                rec.setdefault("ad_format", "video")
            if rec.get("observation_date") and "collected_at" not in rec:
                rec["collected_at"] = rec["observation_date"]
            if rec.get("ad_id") and "ad_url" not in rec and re.fullmatch(r"\d{6,}", str(rec["ad_id"])):
                rec["ad_url"] = f"https://www.facebook.com/ads/library/?id={rec['ad_id']}"
            rec["manual_labels"] = labels
            rec["extra"] = extra
            rec.setdefault("source_file", source_file)
            ad = AdRecord(**rec)
        except (ValidationError, ValueError) as e:
            report.rows_rejected += 1
            msg = e.errors()[0]["msg"] if isinstance(e, ValidationError) else str(e)
            loc = e.errors()[0]["loc"] if isinstance(e, ValidationError) else ()
            report.rejections.append({"row": i, "ad_id": row.get("ad_id") or row.get("id"), "field": ".".join(map(str, loc)), "error": msg})
            continue
        out.append(ad)
        report.rows_valid += 1
        report.synthetic_rows += int(ad.is_synthetic)
        report.sources[ad.source] = report.sources.get(ad.source, 0) + 1
    return out, report


def load_ads(*paths: Union[str, Path]) -> tuple[list[AdRecord], IngestReport]:
    report = IngestReport()
    ads: list[AdRecord] = []
    for p in paths:
        recs, report = validate_rows(rows_from_file(p), source_file=Path(p).name, report=report)
        ads.extend(recs)
    return ads, report


def ads_to_frame(ads: list[AdRecord]) -> pd.DataFrame:
    df = pd.DataFrame([a.model_dump(mode="python") for a in ads])
    if df.empty:
        return pd.DataFrame(columns=list(AdRecord.model_fields))
    for c in DATE_FIELDS:
        df[c] = pd.to_datetime(df[c], errors="coerce")
    df["status"] = df["status"].map(lambda s: getattr(s, "value", s))
    return df
