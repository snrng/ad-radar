"""Competitive Intelligence Agent and Growth Insights Agent.

Both build on an *evidence pack*: deterministic metrics + per-ad labels.
With an LLM available they write profiles, findings and experiments through
structured outputs. Without one, a transparent rule-based generator produces
the same schema from the same evidence, so the pipeline always runs.
"""
from __future__ import annotations

import json
from typing import Any, Callable, Optional

import pandas as pd
from pydantic import BaseModel, Field

from adradar.llm import load_prompt, structured_call
from adradar.metrics.tables import ALL, NON_INFORMATIVE
from adradar.schemas import CompetitorProfile, Experiment, Finding, ICEScore, Provenance

KPI_MENU = {
    "mobile_games": ("IPM, CTR, CPI, video hook rate (3s view rate), video completion rate", "D1 retention, D7 retention, ROAS D7"),
    "ecommerce": ("CTR, CVR, CPA, ROAS", "average order value, refund rate"),
    "fashion": ("CTR, CVR, CPA, ROAS", "return rate, average order value"),
    "beauty": ("CTR, CVR, CPA, ROAS", "repeat purchase rate, return rate"),
    "saas": ("CTR, CPC, sign-up CVR, CPA (trial)", "activation rate, trial-to-paid rate"),
    "consumer_app": ("CTR, CPI, IPM, CVR to sign-up", "activation rate, D7 retention"),
    "generic": ("CTR, CPC, CVR, CPA", "downstream quality metric such as retention or ROAS"),
}


def industry_key(industry: str) -> str:
    s = (industry or "").lower()
    if any(k in s for k in ("game", "puzzle", "gaming")):
        return "mobile_games"
    for k in KPI_MENU:
        if k.replace("_", " ") in s or k in s:
            return k
    if "app" in s:
        return "consumer_app"
    if "commerce" in s or "retail" in s:
        return "ecommerce"
    return "generic"


# --------------------------------------------------------------------------
# Evidence pack
# --------------------------------------------------------------------------
def _records(df: pd.DataFrame, limit: int = 60) -> list[dict]:
    return json.loads(df.head(limit).to_json(orient="records", date_format="iso", default_handler=str))


def build_evidence_pack(ctx: dict, frame: pd.DataFrame, tables: dict[str, Any]) -> dict:
    ads_cols = ["ad_id", "advertiser", "variant_count", "ad_format", "headline", "opening_hook", "hook_category", "creative_concept",
                "emotional_appeal", "messaging_themes", "offer_type", "cta", "is_new", "active_state",
                "creative_group_id", "analysis_inputs", "evidence_source"]
    ads = frame[frame["classified"]][[c for c in ads_cols if c in frame.columns]].copy()
    ads["headline"] = ads["headline"].fillna("").str.slice(0, 120)
    pack = {
        "context": ctx,
        "activity_by_competitor": _records(tables["activity"]),
        "diversity": _records(tables["diversity"]),
        "distributions": {k: _records(v[v["share"] > 0], 80) for k, v in tables["distributions"].items()},
        "cross_competitor_patterns": _records(tables["cross_patterns"][tables["cross_patterns"]["pattern"] != "minor"], 40),
        "underrepresented_in_sample": _records(tables["underrepresented"], 40),
        "creative_reuse_by_competitor": _records(tables["reuse"]) if "reuse" in tables else [],
        "unit_note": "Each row in 'creatives' is one unique creative; variant_count = how many ads re-use it. Shares are over unique creatives.",
        "creatives": _records(ads, 120),
    }
    if tables.get("focal_gaps") is not None and len(tables["focal_gaps"]):
        pack["focal_brand_gaps"] = _records(tables["focal_gaps"], 40)
    return pack


# --------------------------------------------------------------------------
# LLM output schemas
# --------------------------------------------------------------------------
class IntelOutput(BaseModel):
    key_findings: list[Finding] = Field(description="5-8 most important findings for the executive summary")
    competitor_profiles: list[CompetitorProfile]
    cross_competitor_observations: list[Finding]


class GrowthOutput(BaseModel):
    opportunities: list[Finding]
    experiments: list[Experiment]


def llm_intelligence(pack: dict, call: Callable = structured_call) -> IntelOutput:
    user = "EVIDENCE PACK\n" + json.dumps(pack, ensure_ascii=False, default=str)
    return call(load_prompt("competitive_intel_system"), user, IntelOutput, max_tokens=16000)


def llm_growth(pack: dict, n_experiments: int = 6, call: Callable = structured_call) -> GrowthOutput:
    k = industry_key(pack["context"].get("industry", ""))
    prim, sec = KPI_MENU[k]
    system = (load_prompt("growth_insights_system")
              .replace("{kpis}", f"primary candidates: {prim}; guardrail candidates: {sec}")
              .replace("{n_experiments}", str(n_experiments)))
    user = "EVIDENCE PACK\n" + json.dumps(pack, ensure_ascii=False, default=str)
    out = call(system, user, GrowthOutput, max_tokens=24000)
    for e in out.experiments:
        e.generated_by = "llm"
        e.provenance = Provenance.HYPOTHESIS
    return out


# --------------------------------------------------------------------------
# Rule-based fallback (transparent, deterministic)
# --------------------------------------------------------------------------
def _pct(x: float) -> str:
    return f"{x * 100:.0f}%"


def _top(dist: pd.DataFrame, adv: str, n: int = 1) -> list[tuple[str, int, float, int]]:
    d = dist[(dist["advertiser"] == adv) & ~dist["value"].isin(NON_INFORMATIVE)].head(n)
    return [(r.value, int(r.ads), float(r.share), int(r.n_classified)) for r in d.itertuples()]


def _ids(frame: pd.DataFrame, dim: str, value: str, adv: Optional[str] = None, k: int = 6) -> list[str]:
    sub = frame[frame["classified"]]
    if adv and adv != ALL:
        sub = sub[sub["advertiser"] == adv]
    col = sub[dim] if dim in sub else pd.Series(dtype=object)
    m = col.map(lambda v: value in v if isinstance(v, list) else v == value)
    return sub[m]["ad_id"].head(k).tolist()


def rule_intelligence(frame: pd.DataFrame, tables: dict, min_n: int) -> IntelOutput:
    dists = tables["distributions"]
    act = tables["activity"].set_index("advertiser")
    div = tables["diversity"].set_index("advertiser")
    profiles, findings = [], []
    for adv in [a for a in act.index if a != ALL]:
        n = int(act.at[adv, "ads_observed"])
        insufficient = n < min_n
        traits, fnds = [], []
        for dim in ("hook_category", "creative_concept", "emotional_appeal", "offer_type"):
            if dim not in dists:
                continue
            for val, ads, share, nc in _top(dists[dim], adv):
                txt = f"Most frequent {dim.replace('_', ' ')}: {val} ({ads} of {nc} classified ads, {_pct(share)})."
                traits.append(txt)
                fnds.append(Finding(statement=f"{adv}: {txt}", provenance=Provenance.AI_CLASSIFIED,
                                    supporting_ad_ids=_ids(frame, dim, val, adv), metric_refs=[f"distribution.{dim}"],
                                    evidence_level="insufficient" if insufficient else ("strong" if ads >= 5 else "moderate")))
        fmt = frame[frame["advertiser"] == adv]["ad_format"].fillna("not_observed").value_counts()
        summary = (f"{n} ads observed ({int(act.at[adv, 'new_in_period'])} launched in window, "
                   f"{int(act.at[adv, 'unique_creatives'])} unique creatives). "
                   f"Main format: {fmt.index[0]} ({fmt.iloc[0]} of {n}). "
                   f"Hook diversity index {div.at[adv, 'hook_entropy']} (0 = one hook type, 1 = evenly spread).")
        if insufficient:
            summary += f" Sample below {min_n} ads: treat as anecdotal."
        profiles.append(CompetitorProfile(advertiser=adv, summary=summary, distinctive_traits=traits, findings=fnds))

    cross = []
    cp = tables["cross_patterns"]
    for r in cp[cp["pattern"] == "cross_competitor"].head(6).itertuples():
        cross.append(Finding(
            statement=f"{r.dimension.replace('_', ' ').capitalize()} '{r.value}' is prominent (>=20% of ads) at {r.advertisers_prominent} advertisers ({r.prominent_in}); {r.total_ads} ads overall ({_pct(r.overall_share)}).",
            provenance=Provenance.AI_CLASSIFIED, supporting_ad_ids=_ids(frame, r.dimension, r.value),
            metric_refs=["cross_competitor_patterns"], evidence_level="moderate"))
    for r in cp[cp["pattern"] == "competitor_specific"].head(4).itertuples():
        cross.append(Finding(
            statement=f"{r.dimension.replace('_', ' ').capitalize()} '{r.value}' is prominent only at {r.prominent_in} in this sample.",
            provenance=Provenance.AI_CLASSIFIED, supporting_ad_ids=_ids(frame, r.dimension, r.value),
            metric_refs=["cross_competitor_patterns"], evidence_level="moderate"))

    total = act.loc[ALL]
    findings.append(Finding(
        statement=f"{int(total['ads_observed'])} ads from {len(profiles)} advertisers analysed; {int(total['new_in_period'])} launched inside the window and {int(total['unique_creatives'])} unique creatives after variant grouping.",
        provenance=Provenance.CALCULATED, metric_refs=["activity_by_competitor"], evidence_level="strong"))
    top_adv = act.drop(index=ALL)["ads_observed"].sort_values(ascending=False)
    if len(top_adv):
        findings.append(Finding(
            statement=f"{top_adv.index[0]} has the most observed ads ({int(top_adv.iloc[0])}). Observed volume reflects ad library visibility, not spend.",
            provenance=Provenance.CALCULATED, metric_refs=["activity_by_competitor"], evidence_level="moderate"))
    findings.extend(cross[:4])
    return IntelOutput(key_findings=findings, competitor_profiles=profiles, cross_competitor_observations=cross)


def _ice(impact, iw, conf, cw, ease, ew) -> ICEScore:
    return ICEScore(impact=impact, impact_why=iw, confidence=conf, confidence_why=cw, ease=ease, ease_why=ew)


def _conf_from_evidence(n_ads: int, n_adv: int) -> int:
    return max(1, min(7, 1 + n_ads // 3 + n_adv))


def _level(c: int) -> str:
    return "low" if c <= 3 else "medium" if c <= 6 else "high"


def rule_growth(frame: pd.DataFrame, tables: dict, ctx: dict, n_experiments: int = 6) -> GrowthOutput:
    k = industry_key(ctx.get("industry", ""))
    prim, sec = KPI_MENU[k]
    p_kpi, s_kpi, guard = prim.split(", ")[0], prim.split(", ")[1], sec.split(", ")[0]
    brand = ctx.get("focal_brand") or "our product"
    exps, opps = [], []
    cp = tables["cross_patterns"]
    under = tables["underrepresented"]

    # 1. Crowded convention -> differentiate
    hooks = cp[(cp["dimension"] == "hook_category") & (cp["pattern"] == "cross_competitor")]
    alt = under[(under["dimension"] == "hook_category")]
    if len(hooks):
        h = hooks.iloc[0]
        alt_hook = alt.iloc[0]["value"] if len(alt) else "a less common hook"
        ids = _ids(frame, "hook_category", h["value"])
        obs = f"Hook '{h['value']}' is prominent at {h['advertisers_prominent']} advertisers ({h['prominent_in']}), {h['total_ads']} ads, {_pct(h['overall_share'])} of classified ads."
        opps.append(Finding(statement=f"Crowded hook convention: {obs} A distinct opening may stand out in the feed (hypothesis).", provenance=Provenance.INFERRED, supporting_ad_ids=ids, metric_refs=["cross_competitor_patterns"]))
        c = _conf_from_evidence(h["total_ads"], h["advertisers_prominent"])
        exps.append(Experiment(
            title=f"Differentiate the opening: {alt_hook.replace('_', ' ')} vs category-standard {h['value'].replace('_', ' ')}",
            opportunity_type="hook", supporting_observations=[obs], supporting_ad_ids=ids,
            growth_opportunity="Stand out from the dominant category hook.",
            hypothesis=f"If {brand} opens with a {alt_hook.replace('_', ' ')} hook instead of the category-standard {h['value'].replace('_', ' ')} hook, {p_kpi} will increase because the opening differs from what users see from competitors.",
            control_variant=f"Current best creative with a {h['value'].replace('_', ' ')} opening.",
            treatment_variant=f"Same body and end card, opening replaced by a {alt_hook.replace('_', ' ')} hook.",
            variable_tested="opening hook (first 3 seconds / first line)", target_audience_hypothesis="Broad category audience already exposed to competitor ads.",
            primary_kpi=p_kpi, secondary_kpi=s_kpi, guardrail_metric=guard,
            expected_learning="Whether hook differentiation beats category convention for this product.",
            assumptions=["Competitor prevalence reflects what the audience sees often.", "Body and CTA held constant."],
            risks=["Prevalence may reflect that the convention performs well; differentiation can underperform.", "Sample is limited to observed ads."],
            confidence_level=_level(c),
            ice=_ice(7, "Opening drives scroll-stop and early funnel metrics.", c, f"Based on {h['total_ads']} ads at {h['advertisers_prominent']} advertisers; no performance data.", 7, "Swap opening only; reuse existing body."),
            generated_by="rule_based"))

    # 2. Competitor-specific approach -> test the underlying approach
    spec = cp[(cp["pattern"] == "competitor_specific") & cp["dimension"].isin(["creative_concept", "hook_category"])]
    for r in spec.head(2).itertuples():
        ids = _ids(frame, r.dimension, r.value, r.prominent_in)
        obs = f"{r.dimension.replace('_', ' ').capitalize()} '{r.value}' is prominent only at {r.prominent_in} ({r.total_ads} ads in sample)."
        c = _conf_from_evidence(r.total_ads, 1)
        exps.append(Experiment(
            title=f"Test a {r.value.replace('_', ' ')} approach in our own style",
            opportunity_type="creative_testing", supporting_observations=[obs], supporting_ad_ids=ids,
            growth_opportunity="Explore an approach that only one competitor uses heavily.",
            hypothesis=f"If {brand} tests an original {r.value.replace('_', ' ')} creative, {p_kpi} will be at least on par with our current concept because it addresses a motivation that few advertisers in the category target.",
            control_variant="Current top concept.", treatment_variant=f"New original creative built on the {r.value.replace('_', ' ')} approach (not a copy).",
            variable_tested=r.dimension.replace("_", " "), target_audience_hypothesis="Users who respond to this competitor's positioning.",
            primary_kpi=p_kpi, secondary_kpi=s_kpi, guardrail_metric=guard,
            expected_learning="Whether this approach transfers to our product.",
            assumptions=["The approach fits our product truthfully."], risks=["Single-advertiser signal; may be brand-specific.", "Production cost of a new concept."],
            confidence_level=_level(c),
            ice=_ice(6, "New concept can open a new audience pocket.", c, f"Single advertiser, {r.total_ads} ads.", 5, "Requires a new creative concept."),
            generated_by="rule_based"))

    # 3. Offer / promotion
    od = tables["distributions"].get("offer_type")
    if od is not None:
        o = od[(od["advertiser"] == ALL) & ~od["value"].isin(NON_INFORMATIVE)]
        n_cls = int(od[od["advertiser"] == ALL]["n_classified"].max()) if len(od[od["advertiser"] == ALL]) else 0
        if len(o):
            top = o.iloc[0]
            ids = _ids(frame, "offer_type", top["value"])
            obs = f"Offer type '{top['value']}' appears in {int(top['ads'])} of {n_cls} classified ads with an offer label ({_pct(top['share'])})."
            c = _conf_from_evidence(int(top["ads"]), frame[frame["ad_id"].isin(ids)]["advertiser"].nunique())
            exps.append(Experiment(
                title=f"Offer-led message test: {top['value'].replace('_', ' ')}",
                opportunity_type="promo", supporting_observations=[obs], supporting_ad_ids=ids,
                growth_opportunity="Check whether an explicit offer in the ad copy improves response.",
                hypothesis=f"If {brand} states a '{top['value'].replace('_', ' ')}' offer in the headline, {s_kpi} will increase because the value is explicit at first glance.",
                control_variant="Current headline without offer.", treatment_variant=f"Headline leading with a truthful '{top['value'].replace('_', ' ')}' offer.",
                variable_tested="headline offer framing", target_audience_hypothesis="Price- or reward-sensitive users.",
                primary_kpi=s_kpi, secondary_kpi=p_kpi, guardrail_metric=guard,
                expected_learning="Sensitivity of our audience to offer framing.",
                assumptions=["We can run a real offer of this type."], risks=["Offer-led users can have lower quality; watch the guardrail."],
                confidence_level=_level(c),
                ice=_ice(5, "Copy-level change with moderate upside.", c, f"{int(top['ads'])} ads use it.", 9, "Copy change only."),
                generated_by="rule_based"))

    # 4. Format gap
    fmt = frame["ad_format"].fillna("not_observed").value_counts()
    if len(fmt) >= 1:
        rare = [f for f in ("carousel", "video", "single_image") if fmt.get(f, 0) <= max(1, 0.1 * len(frame))]
        if rare:
            f0 = rare[0]
            dom = fmt.index[0]
            ids = frame[frame["ad_format"] == dom]["ad_id"].head(6).tolist()
            obs = f"Format '{dom}' accounts for {int(fmt.iloc[0])} of {len(frame)} ads; '{f0}' appears in {int(fmt.get(f0, 0))}."
            exps.append(Experiment(
                title=f"Format experiment: {f0.replace('_', ' ')} vs {dom.replace('_', ' ')}",
                opportunity_type="format", supporting_observations=[obs], supporting_ad_ids=ids,
                growth_opportunity="Use an under-used format to break visual sameness.",
                hypothesis=f"If {brand} runs the same message as a {f0.replace('_', ' ')}, {p_kpi} will improve because the format is less common in this category feed.",
                control_variant=f"Current {dom.replace('_', ' ')} creative.", treatment_variant=f"Same message adapted to {f0.replace('_', ' ')}.",
                variable_tested="ad format", target_audience_hypothesis="Same audience as control.",
                primary_kpi=p_kpi, secondary_kpi=s_kpi, guardrail_metric=guard,
                expected_learning="Format sensitivity independent of message.",
                assumptions=["Placement supports the format."], risks=["Format may be under-used for a platform reason."],
                confidence_level="low", ice=_ice(5, "Format shifts can matter but are uncertain.", 3, "Absence-based evidence only.", 6, "Needs format adaptation."),
                generated_by="rule_based"))

    # 5. Under-represented messaging theme
    um = under[under["dimension"] == "messaging_themes"]
    if len(um):
        v = um.iloc[0]
        ids = frame[frame["classified"]]["ad_id"].head(5).tolist()
        obs = f"Messaging theme '{v['value']}' appears in {int(v['ads'])} of {int(v['n_classified'])} classified ads ({_pct(v['share'])})."
        exps.append(Experiment(
            title=f"Messaging angle test: {v['value'].replace('_', ' ')}",
            opportunity_type="messaging", supporting_observations=[obs], supporting_ad_ids=ids,
            growth_opportunity="Own a message competitors rarely use, if it is true for our product.",
            hypothesis=f"If {brand} leads with a {v['value'].replace('_', ' ')} message, {s_kpi} will increase because competitors rarely make this claim.",
            control_variant="Current primary message.", treatment_variant=f"Primary message reframed around {v['value'].replace('_', ' ')}.",
            variable_tested="primary message", target_audience_hypothesis="Users motivated by this benefit.",
            primary_kpi=s_kpi, secondary_kpi=p_kpi, guardrail_metric=guard,
            expected_learning="Whether an unclaimed message resonates.",
            assumptions=["The claim is true and supportable for our product."], risks=["Rare usage may mean low audience interest.", "Gap is relative to this sample only."],
            confidence_level="low", ice=_ice(6, "Distinct message can differentiate.", 2, "Based on absence in a small sample.", 8, "Copy change."),
            generated_by="rule_based"))

    exps = sorted(exps, key=lambda e: -e.priority_score)[:n_experiments]
    return GrowthOutput(opportunities=opps, experiments=exps)
