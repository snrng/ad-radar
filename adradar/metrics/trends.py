"""Trend and change detection (deterministic).

Pattern labels:
  established          seen in ads launched before the window AND inside it
  newly_observed       only seen in ads launched inside the window
                       (first observation in THIS dataset, not proof the
                       concept is new to the market)
  increasing/declining share moved >= PP_THRESHOLD between periods
  newly_observed_vs_previous / not_observed_in_current
  stable
  insufficient_evidence  either period has fewer than min_n classified ads
"""
from __future__ import annotations

from datetime import date
from typing import Optional

import numpy as np
import pandas as pd

from adradar.metrics.tables import ALL, NON_INFORMATIVE, _explode, distribution

PP_THRESHOLD = 10.0  # percentage points
MIN_ADS_FOR_VALUE = 2


def pct_change(a: float, b: float) -> Optional[float]:
    if a == 0:
        return None  # undefined, never reported as infinity
    return round((b - a) / a * 100, 1)


def within_period_patterns(df: pd.DataFrame, start: date, dims: list[str]) -> pd.DataFrame:
    """Established vs newly observed inside a single analysis window."""
    s = pd.Timestamp(start)
    rows = []
    for dim in dims:
        ex = _explode(df, dim)
        ex = ex.merge(df[["ad_id", "launch_date"]], on="ad_id", how="left")
        ex = ex[~ex["value"].isin(NON_INFORMATIVE)]
        for (adv, val), grp in list(ex.groupby(["advertiser", "value"])) + [((ALL, v), g) for v, g in ex.groupby("value")]:
            before = (grp["launch_date"] < s).sum()
            inside = (grp["launch_date"] >= s).sum()
            if grp["ad_id"].nunique() < MIN_ADS_FOR_VALUE and adv == ALL:
                label = "insufficient_evidence"
            elif before and inside:
                label = "established"
            elif inside and not before:
                label = "newly_observed"
            else:
                label = "carried_over_only"
            rows.append({"dimension": dim, "advertiser": adv, "value": val, "ads_launched_before": int(before),
                         "ads_launched_in_window": int(inside), "pattern": label})
    return pd.DataFrame(rows)


def compare_periods(df_a: pd.DataFrame, df_b: pd.DataFrame, dims: list[str], min_n: int = 5,
                    label_a: str = "previous", label_b: str = "current") -> dict[str, pd.DataFrame]:
    """df_a = comparison (earlier) period, df_b = main period."""
    # activity
    adv = sorted(set(df_a["advertiser"]) | set(df_b["advertiser"]))
    act = []
    for name in adv + [ALL]:
        a = df_a if name == ALL else df_a[df_a["advertiser"] == name]
        b = df_b if name == ALL else df_b[df_b["advertiser"] == name]
        for metric, fa, fb in [
            ("ads_observed", len(a), len(b)),
            ("new_ads", int(a["is_new"].sum()), int(b["is_new"].sum())),
            ("unique_creatives", a["creative_group_id"].nunique(), b["creative_group_id"].nunique()),
        ]:
            act.append({"advertiser": name, "metric": metric, label_a: fa, label_b: fb,
                        "abs_change": fb - fa, "pct_change": pct_change(fa, fb),
                        "sample_warning": min(len(a), len(b)) < min_n})
    activity = pd.DataFrame(act)

    # share changes per dimension: based on ads LAUNCHED in each period, so
    # an ad running across both windows is not counted twice.
    new_a, new_b = df_a[df_a["is_new"]], df_b[df_b["is_new"]]
    rows = []
    for dim in dims:
        da, db = distribution(new_a, dim), distribution(new_b, dim)
        for name in adv + [ALL]:
            xa = da[da["advertiser"] == name].set_index("value")
            xb = db[db["advertiser"] == name].set_index("value")
            na = int(xa["n_classified"].max()) if len(xa) else 0
            nb = int(xb["n_classified"].max()) if len(xb) else 0
            for val in sorted(set(xa.index) | set(xb.index)):
                ca, cb = int(xa["ads"].get(val, 0)), int(xb["ads"].get(val, 0))
                sa, sb = float(xa["share"].get(val, 0.0)), float(xb["share"].get(val, 0.0))
                pp = round((sb - sa) * 100, 1)
                if na < min_n or nb < min_n:
                    lab = "insufficient_evidence"
                elif ca == 0 and cb >= MIN_ADS_FOR_VALUE:
                    lab = "newly_observed_vs_previous"
                elif cb == 0 and ca >= MIN_ADS_FOR_VALUE:
                    lab = "not_observed_in_current"
                elif pp >= PP_THRESHOLD and cb >= MIN_ADS_FOR_VALUE:
                    lab = "increasing"
                elif pp <= -PP_THRESHOLD and ca >= MIN_ADS_FOR_VALUE:
                    lab = "declining"
                else:
                    lab = "stable"
                rows.append({"dimension": dim, "advertiser": name, "value": val,
                             f"ads_{label_a}": ca, f"ads_{label_b}": cb,
                             f"share_{label_a}": sa, f"share_{label_b}": sb,
                             "pp_change": pp, "pct_change_share": pct_change(sa, sb),
                             f"n_{label_a}": na, f"n_{label_b}": nb, "pattern": lab})
    shares = pd.DataFrame(rows)
    return {"activity": activity, "shares": shares}


def cross_competitor_trend_flags(shares: pd.DataFrame) -> pd.DataFrame:
    """Values moving in the same direction for >= 2 advertisers."""
    if shares.empty:
        return shares
    per = shares[(shares["advertiser"] != ALL) & shares["pattern"].isin(["increasing", "declining", "newly_observed_vs_previous"])]
    g = per.groupby(["dimension", "value", "pattern"])["advertiser"].agg(["nunique", lambda s: ", ".join(sorted(s))]).reset_index()
    g.columns = ["dimension", "value", "pattern", "advertisers", "who"]
    g["scope"] = np.where(g["advertisers"] >= 2, "cross_competitor", "competitor_specific")
    return g.sort_values("advertisers", ascending=False)
