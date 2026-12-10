from datetime import date
from pathlib import Path

from adradar.processing.ingest import load_ads
from adradar.insights.growth import GrowthOutput, IntelOutput
from adradar.pipeline import export_all, run_analysis
from adradar.report.render import render_report
from adradar.schemas import AnalysisConfig, Finding, Provenance

DATA = Path(__file__).resolve().parent.parent / "data" / "demo_synthetic_ads.csv"


def _cfg(**kw):
    base = dict(industry="mobile puzzle games", taxonomy="mobile_puzzle_games", start_date=date(2026, 11, 1),
                end_date=date(2026, 11, 30), mode="competitor_comparison", use_llm=False)
    base.update(kw)
    return AnalysisConfig(**base)


def test_end_to_end_rule_based(tmp_path):
    ads, ingest = load_ads(DATA)
    res = run_analysis(ads, _cfg(), ingest)
    assert res.coverage["ads_selected"] > 0 and res.coverage["synthetic_rows"] == res.coverage["ads_selected"]
    assert ingest.exact_duplicates_removed == 1
    assert res.experiments and all(e.provenance == Provenance.HYPOTHESIS for e in res.experiments)
    assert not [i for i in res.issues if i.severity == "error"]
    html = render_report(res, inline_js=False)
    assert "SYNTHETIC" in html and "Recommended experiments" in html
    paths = export_all(res, tmp_path, html)
    assert all(p.exists() for p in paths.values())


def test_human_labels_override_and_ice_overrides(tmp_path):
    import json
    from adradar.pipeline import apply_ice_overrides
    ads, ingest = load_ads(DATA)
    p = tmp_path / "labels.json"
    p.write_text(json.dumps({"SYN-036": {"hook_category": "level_showcase"}}))
    res = run_analysis(ads, _cfg(labels_path=str(p), mode="new_ads"), ingest)
    row = res.ads_frame.set_index("ad_id").loc["SYN-036"]
    assert row["hook_category"] == "level_showcase" and row["evidence_source"] == "human_verified"
    e = res.experiments[0]
    changed = apply_ice_overrides(res, {e.exp_id: {"impact": 2, "ease": 3}})
    assert changed and e.ice.impact == 2 and e.impact_set_by == "human" and e.ease_set_by == "human"


def test_competitor_filter_and_missing():
    ads, ingest = load_ads(DATA)
    res = run_analysis(ads, _cfg(competitors=["Gemfall Saga (fictional)", "Nonexistent Co"], mode="new_ads"), ingest)
    assert res.coverage["competitors"] == ["Gemfall Saga (fictional)"]
    assert res.coverage["requested_competitors_missing"] == ["Nonexistent Co"]


def test_llm_insights_path_is_verified():
    """LLM text output goes through the same verification; a fabricated claim is flagged."""
    ads, ingest = load_ads(DATA)

    def intel_call(system, user, output_model, **kw):
        return IntelOutput(key_findings=[Finding(statement="Gemfall's ads are winning ads with 99% of spend.", provenance=Provenance.INFERRED, supporting_ad_ids=["SYN-001"])],
                           competitor_profiles=[], cross_competitor_observations=[])

    def growth_call(system, user, output_model, **kw):
        return GrowthOutput(opportunities=[], experiments=[])

    from adradar.insights.verify import OverclaimFlag, OverclaimReview
    seen = {}

    def review_call(system, user, output_model, **kw):
        seen["user"] = user
        return OverclaimReview(flags=[OverclaimFlag(statement_number=1, problem="Implies spend.", safer_wording="Gemfall ran several challenge ads."),
                                      OverclaimFlag(statement_number=99, problem="bogus", safer_wording="x")])

    res = run_analysis(ads, _cfg(use_llm=True), ingest, intel_call=intel_call, growth_call=growth_call, review_call=review_call)
    kinds = {i.kind for i in res.issues}
    assert "performance_claim" in kinds
    over = [i for i in res.issues if i.kind == "llm_overclaim"]
    assert len(over) == 1 and over[0].location == "key finding 1" and "SYN-001" in seen["user"]


def test_partial_run_when_quota_runs_out():
    from adradar.analysis.classify import MultimodalClassifier
    from adradar.analysis.taxonomy import load_taxonomy, build_output_model
    from adradar.llm import QuotaExhausted
    ads, ingest = load_ads(DATA)
    tax = load_taxonomy("mobile_puzzle_games")
    Out = build_output_model(tax)
    n = {"left": 3}

    def call(system, user, output_model, **kw):
        if n["left"] == 0:
            raise QuotaExhausted("daily quota")
        n["left"] -= 1
        base = {k: (f.annotation.__args__[0] if hasattr(f.annotation, "__args__") and f.annotation.__args__ else None)
                for k, f in output_model.model_fields.items()}
        return output_model.model_validate({k: (["unknown"] if "list" in str(output_model.model_fields[k].annotation) else
                                                0.5 if k == "confidence" else "unknown") for k in base})

    clf = MultimodalClassifier(tax, model="gemini-3.5-flash", call=call)
    plan = run_analysis(ads, _cfg(), ingest, classifier=clf, plan_only=True)
    assert plan["to_classify"] == plan["unique_creatives"] > 3 and plan["days_at_free_tier"] >= 1
    res = run_analysis(ads, _cfg(), ingest, classifier=clf)
    assert res.coverage["pending_quota"] == plan["unique_creatives"] - 3
    assert res.limitations[0].startswith("PARTIAL RUN") or res.limitations[1].startswith("PARTIAL RUN")
