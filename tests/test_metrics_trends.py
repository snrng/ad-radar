import pandas as pd

from adradar.metrics.tables import ALL, _entropy, distribution
from adradar.metrics.trends import compare_periods, pct_change


def _frame(rows):
    df = pd.DataFrame(rows)
    df["classified"] = True
    df["creative_group_id"] = df["ad_id"]
    df["is_new"] = True
    return df


def test_distribution_excludes_unknown_and_counts_exactly():
    df = _frame([
        {"ad_id": "1", "advertiser": "A", "hook_category": "challenge", "messaging_themes": ["free_to_use", "fun_entertainment"]},
        {"ad_id": "2", "advertiser": "A", "hook_category": "challenge", "messaging_themes": ["free_to_use"]},
        {"ad_id": "3", "advertiser": "A", "hook_category": "curiosity", "messaging_themes": []},
        {"ad_id": "4", "advertiser": "B", "hook_category": "unknown", "messaging_themes": ["fun_entertainment"]},
    ])
    d = distribution(df, "hook_category").set_index(["advertiser", "value"])
    assert d.loc[("A", "challenge"), "ads"] == 2
    assert d.loc[("A", "challenge"), "share"] == round(2 / 3, 4)
    assert d.loc[(ALL, "challenge"), "n_classified"] == 3   # unknown excluded from denominator
    m = distribution(df, "messaging_themes").set_index(["advertiser", "value"])
    assert m.loc[(ALL, "free_to_use"), "ads"] == 2 and m.loc[(ALL, "fun_entertainment"), "ads"] == 2


def test_pct_change_never_infinite():
    assert pct_change(0, 5) is None
    assert pct_change(4, 6) == 50.0


def test_entropy_bounds():
    assert _entropy(pd.Series([5])) == 0.0
    assert _entropy(pd.Series([3, 3, 3])) == 1.0


def test_period_comparison_labels():
    a = _frame([{"ad_id": f"a{i}", "advertiser": "A", "hook_category": "challenge" if i < 5 else "curiosity"} for i in range(6)])
    b = _frame([{"ad_id": f"b{i}", "advertiser": "A", "hook_category": "challenge" if i < 1 else "offer_led"} for i in range(6)])
    s = compare_periods(a, b, ["hook_category"], min_n=5)["shares"]
    s = s[s["advertiser"] == ALL].set_index("value")
    assert s.loc["challenge", "pattern"] == "declining"
    assert s.loc["challenge", "pp_change"] == round((1 / 6 - 5 / 6) * 100, 1)
    assert s.loc["offer_led", "pattern"] == "newly_observed_vs_previous"
    small = compare_periods(a.head(3), b, ["hook_category"], min_n=5)["shares"]
    assert set(small["pattern"]) == {"insufficient_evidence"}
