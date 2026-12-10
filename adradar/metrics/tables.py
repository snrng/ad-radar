"""Deterministic quantitative analysis (Pandas only, no LLM).

Every number in the report is produced here or in trends.py and is labelled
``calculated``. Unknown labels are excluded from shares and reported
separately, so a missing value is never counted as a category.
"""
from __future__ import annotations

import math
from typing import Optional

import pandas as pd

from adradar.processing.clean import observed_duration_days
from adradar.schemas import UNKNOWN, CreativeAnalysis
from adradar.analysis.taxonomy import Taxonomy

NON_INFORMATIVE = {UNKNOWN, "none_observed", "", None}
ALL = "ALL"


def build_analysis_frame(ads_df: pd.DataFrame, analyses: list[CreativeAnalysis]) -> pd.DataFrame:
    if not analyses:
        cdf = pd.DataFrame(columns=["ad_id"])
    else:
        rows = []
        for a in analyses:
            d = a.model_dump()
            d.update({f"x_{k}": v for k, v in (d.pop("extra_labels") or {}).items()})
            d["classification_method"] = d.pop("method")
            rows.append(d)
        cdf = pd.DataFrame(rows)
        cdf = cdf.drop(columns=[c for c in ("provenance",) if c in cdf])
    df = ads_df.merge(cdf, on="ad_id", how="left", suffixes=("", "_cls"))
    df["classified"] = df["ad_id"].isin({a.ad_id for a in analyses})
    df["observed_duration_days"] = observed_duration_days(df)
    return df


def _dim_col(df: pd.DataFrame, dim: str) -> str:
    return dim if dim in df.columns else f"x_{dim}"


def _explode(df: pd.DataFrame, dim: str) -> pd.DataFrame:
    col = _dim_col(df, dim)
    sub = df[df["classified"]][["ad_id", "advertiser", "creative_group_id", col]].copy()
    sub = sub.rename(columns={col: "value"})
    if sub["value"].map(lambda v: isinstance(v, list)).any():
        sub = sub.explode("value")
    sub["value"] = sub["value"].fillna(UNKNOWN)
    return sub


# --------------------------------------------------------------------------
def activity_by_competitor(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("advertiser")
    out = pd.DataFrame({
        "ads_observed": g["ad_id"].count(),
        "new_in_period": g["is_new"].sum(),
        "active_verified": g["active_state"].apply(lambda s: (s == "verified").sum()),
        "active_unverifiable": g["active_state"].apply(lambda s: (s == "unverifiable").sum()),
        "unique_creatives": g["creative_group_id"].nunique(),
        "variants": g["is_variant"].sum(),
        "classified": g["classified"].sum(),
        "median_observed_duration_days": g["observed_duration_days"].median(),
        "languages": g["language"].apply(lambda s: s.dropna().nunique()),
        "markets": g["market"].apply(lambda s: s.dropna().nunique()),
    }).reset_index()
    total = out.drop(columns="advertiser").sum(numeric_only=True)
    total["median_observed_duration_days"] = df["observed_duration_days"].median()
    total["languages"] = df["language"].dropna().nunique()
    total["markets"] = df["market"].dropna().nunique()
    total["unique_creatives"] = df["creative_group_id"].nunique()
    out = pd.concat([out, pd.DataFrame([{"advertiser": ALL, **total.to_dict()}])], ignore_index=True)
    int_cols = [c for c in out.columns if c not in ("advertiser", "median_observed_duration_days")]
    out[int_cols] = out[int_cols].astype(int)
    return out


def distribution(df: pd.DataFrame, dim: str, include_unknown: bool = False) -> pd.DataFrame:
    """Long table: advertiser, value, ads, share, n_classified.
    share = ads with the value / classified ads with an informative label in that advertiser.
    For multi-label dimensions shares can sum to more than 1."""
    if dim in df.columns or f"x_{dim}" in df.columns:
        sub = _explode(df, dim)
    else:
        return pd.DataFrame(columns=["advertiser", "value", "ads", "share", "n_classified"])
    if not include_unknown:
        sub = sub[~sub["value"].isin(NON_INFORMATIVE)]
    parts = []
    for adv, grp in [(ALL, sub)] + list(sub.groupby("advertiser")):
        n = grp["ad_id"].nunique()
        c = grp.groupby("value")["ad_id"].nunique().rename("ads").reset_index()
        c["advertiser"] = adv
        c["n_classified"] = n
        c["share"] = (c["ads"] / n).round(4) if n else 0.0
        parts.append(c)
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    return out.sort_values(["advertiser", "ads"], ascending=[True, False]).reset_index(drop=True)


def unknown_rate(df: pd.DataFrame, dim: str) -> float:
    sub = df[df["classified"]]
    if sub.empty:
        return 1.0
    col = _dim_col(df, dim)
    if col not in sub:
        return 1.0
    v = sub[col].map(lambda x: (not x) or x == UNKNOWN or x == [] if not isinstance(x, list) else len(x) == 0)
    return round(float(v.mean()), 4)


def metadata_distribution(df: pd.DataFrame, col: str) -> pd.DataFrame:
    parts = []
    for adv, grp in [(ALL, df)] + list(df.groupby("advertiser")):
        s = grp[col].fillna("not_observed")
        c = s.value_counts().rename_axis("value").reset_index(name="ads")
        c["advertiser"] = adv
        c["n_classified"] = len(grp)  # denominator = all ads (metadata, not labels)
        c["share"] = (c["ads"] / len(grp)).round(4)
        parts.append(c)
    return pd.concat(parts, ignore_index=True)


def _entropy(counts: pd.Series) -> float:
    n = counts.sum()
    if n == 0 or len(counts) <= 1:
        return 0.0
    h = -sum((c / n) * math.log(c / n) for c in counts if c)
    return round(h / math.log(len(counts)), 3) if len(counts) > 1 else 0.0


def creative_diversity(df: pd.DataFrame) -> pd.DataFrame:
    """Normalised Shannon entropy (0 = all one category, 1 = perfectly even)
    over hook_category and creative_concept, plus unique-creative ratio."""
    rows = []
    for adv, grp in [(ALL, df)] + list(df.groupby("advertiser")):
        c = grp[grp["classified"]]
        hooks = c["hook_category"][~c["hook_category"].isin(NON_INFORMATIVE)].value_counts() if "hook_category" in c else pd.Series(dtype=int)
        concepts = c["creative_concept"][~c["creative_concept"].isin(NON_INFORMATIVE)].value_counts() if "creative_concept" in c else pd.Series(dtype=int)
        rows.append({
            "advertiser": adv,
            "ads": len(grp),
            "unique_creatives": grp["creative_group_id"].nunique(),
            "unique_creative_ratio": round(grp["creative_group_id"].nunique() / len(grp), 3) if len(grp) else 0,
            "distinct_hooks": int(hooks.size),
            "hook_entropy": _entropy(hooks),
            "distinct_concepts": int(concepts.size),
            "concept_entropy": _entropy(concepts),
        })
    return pd.DataFrame(rows)


CROSS_COLUMNS = ["dimension", "value", "advertisers_using", "advertisers_prominent", "prominent_in",
                 "total_ads", "overall_share", "pattern", "n_advertisers"]


def cross_competitor_patterns(df: pd.DataFrame, dims: list[str], min_share: float = 0.2) -> pd.DataFrame:
    """For each taxonomy value: how many advertisers use it with share >= min_share.
    pattern = cross_competitor (>=2 advertisers) | competitor_specific (exactly 1)."""
    rows = []
    n_adv = df["advertiser"].nunique()
    for dim in dims:
        dist = distribution(df, dim)
        per = dist[dist["advertiser"] != ALL]
        for val, grp in per.groupby("value"):
            strong = grp[grp["share"] >= min_share]
            overall = dist[(dist["advertiser"] == ALL) & (dist["value"] == val)]
            rows.append({
                "dimension": dim, "value": val,
                "advertisers_using": int(grp["advertiser"].nunique()),
                "advertisers_prominent": int(strong["advertiser"].nunique()),
                "prominent_in": ", ".join(sorted(strong["advertiser"])),
                "total_ads": int(overall["ads"].iloc[0]) if len(overall) else 0,
                "overall_share": float(overall["share"].iloc[0]) if len(overall) else 0.0,
                "pattern": ("cross_competitor" if strong["advertiser"].nunique() >= 2
                            else "competitor_specific" if strong["advertiser"].nunique() == 1
                            else "minor"),
                "n_advertisers": n_adv,
            })
    out = pd.DataFrame(rows, columns=CROSS_COLUMNS)
    return out.sort_values(["dimension", "total_ads"], ascending=[True, False]).reset_index(drop=True) if len(out) else out


def underrepresented(df: pd.DataFrame, tax: Taxonomy, dims: list[str], max_share: float = 0.05) -> pd.DataFrame:
    """Taxonomy values observed in <= max_share of classified ads (including 0).
    These are *gaps in the observed sample*, not proof of a market gap."""
    rows = []
    for dim in dims:
        dist = distribution(df, dim)
        overall = dist[dist["advertiser"] == ALL].set_index("value")
        n = int(overall["n_classified"].max()) if len(overall) else 0
        for val in tax.values(dim):
            if val in NON_INFORMATIVE or val == "other":
                continue
            ads = int(overall["ads"].get(val, 0))
            share = round(ads / n, 4) if n else 0.0
            if share <= max_share:
                rows.append({"dimension": dim, "value": val, "ads": ads, "share": share, "n_classified": n})
    return pd.DataFrame(rows, columns=["dimension", "value", "ads", "share", "n_classified"])


def launches_over_time(df: pd.DataFrame, freq: str = "W-MON") -> pd.DataFrame:
    sub = df[df["launch_date"].notna()]
    if sub.empty:
        return pd.DataFrame(columns=["period", "advertiser", "launches"])
    out = (sub.groupby([pd.Grouper(key="launch_date", freq=freq, label="left", closed="left"), "advertiser"])["ad_id"]
              .count().rename("launches").reset_index().rename(columns={"launch_date": "period"}))
    return out


def focal_gaps(df: pd.DataFrame, focal: Optional[str], dims: list[str]) -> pd.DataFrame:
    """Values competitors use that the focal brand does not (and vice versa)."""
    if not focal:
        return pd.DataFrame()
    focal_l = focal.strip().lower()
    is_focal = (df["advertiser"].str.lower() == focal_l) | (df["brand"].fillna("").str.lower() == focal_l)
    if not is_focal.any():
        return pd.DataFrame()
    rows = []
    for dim in dims:
        f_vals = set(_explode(df[is_focal], dim)["value"]) - NON_INFORMATIVE
        c_dist = distribution(df[~is_focal], dim)
        c_all = c_dist[c_dist["advertiser"] == ALL]
        for _, r in c_all.iterrows():
            if r["value"] not in f_vals:
                users = c_dist[(c_dist["advertiser"] != ALL) & (c_dist["value"] == r["value"])]["advertiser"].tolist()
                rows.append({"dimension": dim, "value": r["value"], "gap": "used_by_competitors_not_focal",
                             "competitor_ads": int(r["ads"]), "competitor_share": r["share"], "competitors": ", ".join(users)})
        for v in f_vals - set(c_all["value"]):
            rows.append({"dimension": dim, "value": v, "gap": "focal_only", "competitor_ads": 0, "competitor_share": 0.0, "competitors": ""})
    return pd.DataFrame(rows)
