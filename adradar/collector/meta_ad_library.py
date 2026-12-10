"""Meta Ad Library API connector (optional, experimental).

Requirements and constraints (check Meta's current documentation before use):
* An access token from a Meta developer app with Ad Library API access
  (identity verification required). Set META_ACCESS_TOKEN.
* For commercial (non-political) ads the API returns ads delivered in the
  EU / UK (DSA transparency). For other markets use the Ad Library website and
  the manual import template instead.
* The API does not return spend, impressions or targeting for commercial ads,
  and AdRadar never estimates them.
* Respect Meta's terms and rate limits. Media files are not downloaded.

The connector only maps API fields into AdRadar's schema; everything else
(validation, dedup, analysis) is shared with manual imports.
"""
from __future__ import annotations

import json
import os
import time
import urllib.parse
import urllib.request
from datetime import date
from typing import Iterator, Optional

from adradar.schemas import AdRecord

API_VERSION = os.environ.get("ADRADAR_META_API_VERSION", "v23.0")
BASE = f"https://graph.facebook.com/{API_VERSION}/ads_archive"
FIELDS = ["id", "page_name", "page_id", "ad_snapshot_url", "ad_creation_time", "ad_delivery_start_time",
          "ad_delivery_stop_time", "ad_creative_bodies", "ad_creative_link_titles",
          "ad_creative_link_descriptions", "ad_creative_link_captions", "languages", "publisher_platforms"]


def _get(url: str, retries: int = 3) -> dict:
    for i in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                return json.loads(r.read().decode())
        except Exception:  # noqa: BLE001
            if i == retries - 1:
                raise
            time.sleep(2 ** i)
    return {}


def fetch_ads(search_terms: Optional[str] = None, page_ids: Optional[list[str]] = None, countries: list[str] = ("DE",),
              start: Optional[date] = None, end: Optional[date] = None, limit: int = 100,
              token: Optional[str] = None, active_status: str = "ALL") -> Iterator[dict]:
    token = token or os.environ.get("META_ACCESS_TOKEN")
    if not token:
        raise RuntimeError("Set META_ACCESS_TOKEN to use the Meta Ad Library API, or use manual CSV import.")
    params = {
        "access_token": token, "ad_type": "ALL", "ad_active_status": active_status,
        "ad_reached_countries": json.dumps(list(countries)), "fields": ",".join(FIELDS), "limit": min(limit, 100),
    }
    if search_terms:
        params["search_terms"] = search_terms
    if page_ids:
        params["search_page_ids"] = json.dumps(page_ids)
    if start:
        params["ad_delivery_date_min"] = start.isoformat()
    if end:
        params["ad_delivery_date_max"] = end.isoformat()
    url = BASE + "?" + urllib.parse.urlencode(params)
    n = 0
    while url and n < limit:
        data = _get(url)
        for row in data.get("data", []):
            yield row
            n += 1
            if n >= limit:
                return
        url = (data.get("paging") or {}).get("next")


def to_record(row: dict, market: Optional[str], observed: date) -> AdRecord:
    def first(v):
        return v[0] if isinstance(v, list) and v else v
    stop = row.get("ad_delivery_stop_time")
    return AdRecord(
        ad_id=str(row["id"]), advertiser=row.get("page_name") or "unknown", platform="meta",
        ad_url=row.get("ad_snapshot_url"),
        launch_date=(row.get("ad_delivery_start_time") or "")[:10] or None,
        end_date=stop[:10] if stop else None,
        status="inactive" if stop else "active", observation_date=observed, market=market,
        language=first(row.get("languages")),
        ad_text=" || ".join(row.get("ad_creative_bodies") or []) or None,
        headline=first(row.get("ad_creative_link_titles")),
        description=first(row.get("ad_creative_link_descriptions")),
        landing_page_url=first(row.get("ad_creative_link_captions")),
        source="meta_ad_library_api", collected_at=observed,
    )
