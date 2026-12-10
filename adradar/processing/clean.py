"""Data processing component: cleaning, duplicate and variant detection,
scope filtering and date-window logic. Fully deterministic."""
from __future__ import annotations

import re
import unicodedata
from datetime import date
from difflib import SequenceMatcher
from typing import Optional

import pandas as pd

VARIANT_TEXT_SIMILARITY = 0.88


def normalize_text(s: Optional[str]) -> str:
    if not s or (isinstance(s, float) and pd.isna(s)):
        return ""
    s = unicodedata.normalize("NFKC", str(s)).lower()
    s = re.sub(r"https?://\S+", " ", s)
    s = re.sub(r"[^\w\s%#]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def remove_exact_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Same platform + ad_id observed more than once: keep the most recent
    observation (it carries the freshest status)."""
    if df.empty:
        return df, 0
    before = len(df)
    df = (df.assign(_obs=df["observation_date"].fillna(pd.Timestamp.min))
            .sort_values(["platform", "ad_id", "_obs"])
            .drop_duplicates(["platform", "ad_id"], keep="last")
            .drop(columns="_obs")
            .reset_index(drop=True))
    return df, before - len(df)


class _UF:
    def __init__(self, n): self.p = list(range(n))
    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x
    def union(self, a, b): self.p[self.find(a)] = self.find(b)


MIN_TEXT_FOR_GROUPING = 25


def assign_creative_groups(df: pd.DataFrame, threshold: float = VARIANT_TEXT_SIMILARITY) -> pd.DataFrame:
    """Group ads that are variants of one creative (same advertiser and either
    a shared media reference or near-identical copy). Adds creative_group_id,
    group_size and is_variant (True for every member after the first)."""
    df = df.copy()
    if df.empty:
        df["creative_group_id"] = []
        df["group_size"] = []
        df["is_variant"] = []
        return df
    text = (df["headline"].fillna("") + " " + df["ad_text"].fillna("")).map(normalize_text)
    uf = _UF(len(df))
    for adv, idx in df.groupby("advertiser").groups.items():
        idx = list(idx)
        for i_pos, i in enumerate(idx):
            mi = set(df.at[i, "media_refs"] or [])
            for j in idx[i_pos + 1:]:
                mj = set(df.at[j, "media_refs"] or [])
                same_media = bool(mi & mj)
                ti, tj = text[i], text[j]
                # short copy ("Play now", a page name) is too generic to prove two ads share a creative
                same_text = len(ti) >= MIN_TEXT_FOR_GROUPING and len(tj) >= MIN_TEXT_FOR_GROUPING and (ti == tj or SequenceMatcher(None, ti, tj).ratio() >= threshold)
                if same_media or same_text:
                    uf.union(i, j)
    roots = [uf.find(i) for i in range(len(df))]
    # stable, readable group ids
    order = {}
    for r in roots:
        order.setdefault(r, len(order) + 1)
    df["creative_group_id"] = [f"CG{order[r]:03d}" for r in roots]
    df["group_size"] = df.groupby("creative_group_id")["ad_id"].transform("count")
    df = df.sort_values(["creative_group_id", "launch_date", "ad_id"], na_position="last")
    df["is_variant"] = df.duplicated("creative_group_id", keep="first")
    return df.sort_index()


def _match_any(series: pd.Series, wanted: list[str]) -> pd.Series:
    w = {x.strip().lower() for x in wanted if x.strip()}
    return series.fillna("").str.strip().str.lower().isin(w)


def filter_scope(df: pd.DataFrame, competitors: list[str], market: Optional[str],
                 platform: Optional[str], focal_brand: Optional[str] = None) -> pd.DataFrame:
    out = df
    if competitors:
        names = list(competitors) + ([focal_brand] if focal_brand else [])
        out = out[_match_any(out["advertiser"], names) | _match_any(out["brand"], names)]
    if market:
        m = market.strip().lower()
        out = out[out["market"].fillna("").str.lower().str.contains(m, regex=False) | out["market"].isna()]
    if platform:
        out = out[out["platform"].fillna("").str.lower() == platform.strip().lower()]
    return out


def flag_period(df: pd.DataFrame, start: date, end: date, prefix: str = "") -> pd.DataFrame:
    """Adds:
    {prefix}is_new        launch_date observed inside [start, end]
    {prefix}active_state  verified | unverifiable | not_active
      verified: launch <= end AND (end_date >= start OR (no end_date AND
                status observed active on an observation date >= start))
      unverifiable: launch <= end but no end_date and no qualifying observation
    """
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    df = df.copy()
    ld, ed, od = df["launch_date"], df["end_date"], df["observation_date"]
    df[f"{prefix}is_new"] = ld.between(s, e) & ld.notna()
    launched_before_end = ld.notna() & (ld <= e)
    ended_after_start = ed.notna() & (ed >= s)
    observed_active = ed.isna() & (df["status"] == "active") & od.notna() & (od >= s)
    verified = launched_before_end & (ended_after_start | observed_active)
    unverifiable = launched_before_end & ~verified & ed.isna()
    df[f"{prefix}active_state"] = "not_active"
    df.loc[unverifiable, f"{prefix}active_state"] = "unverifiable"
    df.loc[verified, f"{prefix}active_state"] = "verified"
    return df


def observed_duration_days(df: pd.DataFrame) -> pd.Series:
    """Days between launch and end_date (or last observation if still running).
    Longevity is NOT an effectiveness signal; reported as activity only."""
    stop = df["end_date"].fillna(df["observation_date"])
    return (stop - df["launch_date"]).dt.days


def cap_per_competitor(df: pd.DataFrame, n: Optional[int]) -> pd.DataFrame:
    if not n:
        return df
    return (df.sort_values(["advertiser", "launch_date", "ad_id"], ascending=[True, False, True])
              .groupby("advertiser", group_keys=False).head(n))


def select_for_mode(df: pd.DataFrame, mode: str) -> pd.DataFrame:
    if mode == "new_ads":
        return df[df["is_new"]]
    # competitor_comparison: anything new OR verifiably active in the window
    return df[df["is_new"] | (df["active_state"] == "verified")]


def _hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


MIN_COMPARABLE_FRAMES = 3   # videos: at least this many informative frame pairs
MAX_FRAME_DISTANCE = 10     # and no single pair may differ more than this (bits of 64)


def visual_distance(fa: list, fb: list) -> Optional[float]:
    """Mean dHash distance between two frame lists, matched by timestamp
    (or by position for images). Near-uniform frames (black / loading) are
    ignored. Returns None when there is too little to compare, so two ads
    are never merged on blank frames alone."""
    fa = [f for f in fa if f.informative]
    fb = [f for f in fb if f.informative]
    if not fa or not fb:
        return None
    if all(f.t is not None for f in fa + fb):
        pairs = []
        for f in fa:
            g = min(fb, key=lambda x: abs(x.t - f.t))
            if abs(g.t - f.t) <= 0.25:
                pairs.append((f, g))
    else:
        pairs = list(zip(fa, fb))
    timed = all(f.t is not None for f in fa + fb)
    if not pairs or (timed and len(pairs) < MIN_COMPARABLE_FRAMES):
        return None
    dists = [_hamming(a.dhash, b.dhash) for a, b in pairs]
    if max(dists) > MAX_FRAME_DISTANCE:
        return float(max(dists))  # some frame clearly differs: different creative
    return sum(dists) / len(dists)


def merge_visual_groups(df: pd.DataFrame, media: dict, max_distance: float = 4.0,
                        text_threshold: float = VARIANT_TEXT_SIMILARITY) -> pd.DataFrame:
    """Same video = one creative. Rebuilds the creative groups once media is known:

    * two ads that both have frames are the same creative only if the frames
      match (perceptual hash). Identical copy is NOT enough: advertisers run
      one caption over many different videos.
    * ads without frames fall back to shared media references or
      near-identical copy (as in assign_creative_groups).
    Always within one advertiser."""
    if df.empty or not media:
        return df
    df = df.copy()
    idx = list(df.index)
    uf = _UF(len(idx))
    pos = {i: k for k, i in enumerate(idx)}
    text = (df["headline"].fillna("") + " " + df["ad_text"].fillna("")).map(normalize_text)
    for adv, sub in df.groupby("advertiser"):
        items = [(i, media.get(df.at[i, "ad_id"])) for i in sub.index]
        for a in range(len(items)):
            for b in range(a + 1, len(items)):
                (i, mi), (j, mj) = items[a], items[b]
                vis_i, vis_j = bool(mi and mi.frames), bool(mj and mj.frames)
                if vis_i and vis_j:
                    if mi.route != mj.route:
                        continue
                    d = visual_distance(mi.frames, mj.frames)
                    if d is not None and d <= max_distance:
                        uf.union(pos[i], pos[j])
                    continue
                ri, rj = set(df.at[i, "media_refs"] or []), set(df.at[j, "media_refs"] or [])
                ti, tj = text[i], text[j]
                same_text = (len(ti) >= MIN_TEXT_FOR_GROUPING and len(tj) >= MIN_TEXT_FOR_GROUPING
                             and (ti == tj or SequenceMatcher(None, ti, tj).ratio() >= text_threshold))
                if (ri & rj) or same_text:
                    uf.union(pos[i], pos[j])
    roots = [uf.find(pos[i]) for i in idx]
    order: dict[int, int] = {}
    for r in roots:
        order.setdefault(r, len(order) + 1)
    df["creative_group_id"] = [f"CG{order[r]:03d}" for r in roots]
    df["group_size"] = df.groupby("creative_group_id")["ad_id"].transform("count")
    df = df.sort_values(["creative_group_id", "launch_date", "ad_id"], na_position="last")
    df["is_variant"] = df.duplicated("creative_group_id", keep="first")
    return df.sort_index()


def representatives(df: pd.DataFrame) -> pd.DataFrame:
    """One row per creative group (earliest launch), with variant_count and the
    ids of every ad that re-uses the creative."""
    if df.empty:
        return df.assign(variant_count=[], variant_ad_ids=[])
    g = df.groupby("creative_group_id")
    counts = g["ad_id"].count().rename("variant_count")
    ids = g["ad_id"].apply(lambda s: "|".join(sorted(s))).rename("variant_ad_ids")
    reps = (df.sort_values(["creative_group_id", "launch_date", "ad_id"], na_position="last")
              .drop_duplicates("creative_group_id", keep="first"))
    return reps.merge(counts, left_on="creative_group_id", right_index=True).merge(
        ids, left_on="creative_group_id", right_index=True)
