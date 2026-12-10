"""Plotly figures, all built from the analysed dataset tables."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from adradar.metrics.tables import ALL

PALETTE = ["#4F46E5", "#0EA5E9", "#10B981", "#F59E0B", "#EF4444", "#8B5CF6", "#EC4899", "#14B8A6", "#64748B", "#A3A3A3"]
LAYOUT = dict(template="plotly_white", font=dict(family="Inter, system-ui, sans-serif", size=12, color="#0F172A"),
              margin=dict(l=10, r=10, t=48, b=10), colorway=PALETTE, legend=dict(orientation="h", y=-0.2),
              title_font=dict(size=14))


def _style(fig: go.Figure, title: str, height: int = 360) -> go.Figure:
    fig.update_layout(title=title, height=height, **LAYOUT)
    return fig


def _empty(title: str) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text="Not enough data", showarrow=False, font=dict(color="#64748B"))
    fig.update_xaxes(visible=False); fig.update_yaxes(visible=False)
    return _style(fig, title, 220)


def volume_by_competitor(activity: pd.DataFrame) -> go.Figure:
    d = activity[activity["advertiser"] != ALL]
    if d.empty:
        return _empty("Observed ads by competitor")
    long = d.melt(id_vars="advertiser", value_vars=["ads_observed", "new_in_period", "active_verified"],
                  var_name="measure", value_name="ads")
    long["measure"] = long["measure"].map({"ads_observed": "Observed", "new_in_period": "Launched in window", "active_verified": "Verified active"})
    fig = px.bar(long, x="advertiser", y="ads", color="measure", barmode="group", text="ads")
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_xaxes(title=None); fig.update_yaxes(title="Ads")
    return _style(fig, "Observed ads by competitor")


def share_by_competitor(dist: pd.DataFrame, title: str, top_n: int = 8) -> go.Figure:
    d = dist[dist["advertiser"] != ALL]
    if d.empty:
        return _empty(title)
    top = dist[dist["advertiser"] == ALL].head(top_n)["value"].tolist()
    d = d.copy()
    d["value"] = d["value"].where(d["value"].isin(top), "other")
    d = d.groupby(["advertiser", "value"], as_index=False).agg(ads=("ads", "sum"), n=("n_classified", "max"))
    d["share_pct"] = (d["ads"] / d["n"] * 100).round(1)
    fig = px.bar(d, y="advertiser", x="share_pct", color="value", orientation="h",
                 hover_data={"ads": True, "n": True}, category_orders={"value": top + ["other"]})
    fig.update_xaxes(title="% of classified ads (multi-label can exceed 100%)", ticksuffix="%")
    fig.update_yaxes(title=None)
    return _style(fig, title, 120 + 45 * d["advertiser"].nunique())


def heatmap(dist: pd.DataFrame, title: str, top_n: int = 12) -> go.Figure:
    d = dist[dist["advertiser"] != ALL]
    if d.empty:
        return _empty(title)
    top = dist[dist["advertiser"] == ALL].head(top_n)["value"].tolist()
    m = d[d["value"].isin(top)].pivot_table(index="value", columns="advertiser", values="share", fill_value=0).reindex(top)
    fig = go.Figure(go.Heatmap(z=(m.values * 100).round(0), x=m.columns, y=m.index, colorscale="Blues",
                               text=(m.values * 100).round(0), texttemplate="%{text:.0f}%", hovertemplate="%{y} · %{x}: %{z:.0f}%<extra></extra>",
                               colorbar=dict(title="% ads")))
    return _style(fig, title, 140 + 28 * len(m))


def launches_timeline(tl: pd.DataFrame) -> go.Figure:
    if tl.empty:
        return _empty("Ad launches over time (by week)")
    fig = px.bar(tl, x="period", y="launches", color="advertiser")
    fig.update_xaxes(title=None); fig.update_yaxes(title="New ads launched")
    return _style(fig, "Ad launches over time (by week)")


def diversity_chart(div: pd.DataFrame) -> go.Figure:
    d = div[div["advertiser"] != ALL]
    if d.empty:
        return _empty("Creative diversity")
    fig = go.Figure()
    fig.add_bar(x=d["advertiser"], y=d["hook_entropy"], name="Hook diversity (0-1)")
    fig.add_bar(x=d["advertiser"], y=d["concept_entropy"], name="Concept diversity (0-1)")
    fig.add_bar(x=d["advertiser"], y=d["unique_creative_ratio"], name="Unique creative ratio")
    fig.update_layout(barmode="group"); fig.update_yaxes(range=[0, 1.05])
    return _style(fig, "Creative diversity")


def period_change_chart(shares: pd.DataFrame, dim: str) -> go.Figure:
    d = shares[(shares["advertiser"] == ALL) & (shares["dimension"] == dim)]
    if d.empty:
        return _empty(f"Change in {dim.replace('_', ' ')} share")
    d = d.reindex(d["pp_change"].abs().sort_values(ascending=False).index).head(12)
    colors = ["#10B981" if v > 0 else "#EF4444" for v in d["pp_change"]]
    fig = go.Figure(go.Bar(x=d["pp_change"], y=d["value"], orientation="h", marker_color=colors,
                           text=[f"{v:+.1f} pp" for v in d["pp_change"]], textposition="outside", cliponaxis=False))
    fig.update_xaxes(title="Percentage-point change in share (current vs previous)")
    return _style(fig, f"Change in {dim.replace('_', ' ')} share", 140 + 28 * len(d))


def ice_chart(exps) -> go.Figure:
    if not exps:
        return _empty("Experiment prioritisation")
    df = pd.DataFrame([{"title": e.title[:55], "Impact": e.ice.impact, "Confidence": e.ice.confidence, "Ease": e.ice.ease,
                        "score": e.priority_score} for e in exps]).sort_values("score")
    fig = go.Figure()
    for k, c in zip(["Impact", "Confidence", "Ease"], PALETTE):
        fig.add_bar(y=df["title"], x=df[k], name=k, orientation="h", marker_color=c)
    fig.update_layout(barmode="group"); fig.update_xaxes(range=[0, 10.5], title="Score (1-10)")
    return _style(fig, "Experiment prioritisation (ICE components)", 140 + 60 * len(df))


def build_figures(tables: dict, experiments) -> dict[str, go.Figure]:
    dists = tables["distributions"]
    figs = {
        "volume": volume_by_competitor(tables["activity"]),
        "timeline": launches_timeline(tables["timeline"]),
        "format": share_by_competitor(tables["format_dist"], "Ad format mix"),
        "hooks": share_by_competitor(dists["hook_category"], "Hook categories by competitor") if "hook_category" in dists else None,
        "hook_heatmap": heatmap(dists["hook_category"], "Hook category matrix (% of each competitor's ads)") if "hook_category" in dists else None,
        "concepts": heatmap(dists["creative_concept"], "Creative concept matrix") if "creative_concept" in dists else None,
        "themes": heatmap(dists["messaging_themes"], "Messaging theme matrix") if "messaging_themes" in dists else None,
        "emotions": share_by_competitor(dists["emotional_appeal"], "Emotional appeal") if "emotional_appeal" in dists else None,
        "cta": share_by_competitor(tables["cta_dist"], "Call-to-action mix"),
        "diversity": diversity_chart(tables["diversity"]),
        "ice": ice_chart(experiments),
    }
    return {k: v for k, v in figs.items() if v is not None}
