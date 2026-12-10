from datetime import date

import pandas as pd
import pytest
from pydantic import ValidationError

from adradar.analysis.classify import LLMClassifier, RuleClassifier
from adradar.schemas import AdRecord, Experiment, Finding, ICEScore, Provenance
from adradar.analysis.taxonomy import build_output_model, load_taxonomy
from adradar.insights.verify import verify

TAX = load_taxonomy("mobile_puzzle_games")


def test_taxonomy_extends_default():
    assert "challenge" in TAX.values("hook_category")          # from default
    assert "fake_gameplay_puzzle" in TAX.values("hook_category")  # from pack


def test_output_model_rejects_invented_category():
    M = build_output_model(TAX)
    base = {d: ([] if TAX.dimensions[d].multi else "unknown") for d in TAX.dimensions}
    base.update(opening_hook="x", primary_message="x", secondary_messages=[], value_proposition="x", product_benefits=[],
                pain_points=[], urgency_scarcity=False, social_proof=False, creative_theme="x", target_audience_hypothesis="x",
                localization_notes="x", demo_approach="x", differentiation_notes="x", confidence=0.5, rationale="x")
    M(**base)
    with pytest.raises(ValidationError):
        M(**{**base, "hook_category": "made_up_hook"})


def test_no_visual_claims_without_observation():
    ad = AdRecord(ad_id="v1", advertiser="X", media_type="video", ad_format="video", ad_text="Huge combo! Rockets clear the board.")
    ca = RuleClassifier(TAX).classify(ad)
    assert ca.visual_style == "unknown" and ca.narrative_structure == "unknown"
    assert ca.opening_hook.startswith("(copy)")


def test_llm_classifier_with_mock():
    M = build_output_model(TAX)

    def fake_call(system, user, output_model, **kw):
        assert "Video content was NOT accessible" in user
        d = {dname: ([] if TAX.dimensions[dname].multi else "unknown") for dname in TAX.dimensions}
        d.update(hook_category="challenge", creative_concept="booster_combo_showcase", visual_style="gameplay_capture",
                 opening_hook="Huge combo!", primary_message="Big combos", secondary_messages=[], value_proposition="fun",
                 product_benefits=[], pain_points=[], urgency_scarcity=False, social_proof=False, creative_theme="combo",
                 target_audience_hypothesis="Likely casual players", localization_notes="en", demo_approach="none",
                 differentiation_notes="", confidence=0.6, rationale="'Huge combo!'")
        return output_model(**d)

    ad = AdRecord(ad_id="v1", advertiser="X", media_type="video", ad_text="Huge combo!")
    ca = LLMClassifier(TAX, call=fake_call).classify(ad)
    assert ca.hook_category == "challenge"
    assert ca.visual_style == "unknown"  # guardrail overrides the model's unsupported visual claim


def _exp(ids, conf=8, text="Test a new hook"):
    return Experiment(title=text, opportunity_type="hook", supporting_observations=["obs"], supporting_ad_ids=ids,
                      growth_opportunity="x", hypothesis="If we..., then IPM...", control_variant="a", treatment_variant="b",
                      variable_tested="hook", target_audience_hypothesis="x", primary_kpi="IPM", secondary_kpi="CTR",
                      guardrail_metric="D1", expected_learning="x", assumptions=[], risks=[], confidence_level="high",
                      ice=ICEScore(impact=5, impact_why="", confidence=conf, confidence_why="", ease=5, ease_why=""))


def test_verification_catches_bad_claims():
    frame = pd.DataFrame({"ad_id": ["1", "2"], "first_3s_notes": [None, None], "transcript": [None, None], "visual_notes": [None, None]})
    tables = {"d": pd.DataFrame({"share": [0.25]})}
    findings = [
        ("f1", Finding(statement="Acme's best-performing creative uses challenge hooks.", provenance=Provenance.INFERRED, supporting_ad_ids=["1"])),
        ("f2", Finding(statement="25% of ads use challenge hooks.", provenance=Provenance.CALCULATED, metric_refs=["d"])),
        ("f3", Finding(statement="40% of ads use curiosity, which clearly proves the trend.", provenance=Provenance.INFERRED, supporting_ad_ids=["99"])),
        ("f4", Finding(statement="The voiceover opens with a question.", provenance=Provenance.AI_CLASSIFIED, supporting_ad_ids=["1"])),
    ]
    exps = [_exp(["1", "404"])]
    issues, corrections = verify(findings, exps, frame, tables)
    kinds = {(i.location, i.kind) for i in issues}
    assert ("f1", "performance_claim") in kinds
    assert not any(loc == "f2" for loc, _ in kinds)
    assert {("f3", "number_mismatch"), ("f3", "overconfidence"), ("f3", "unknown_ad_id")} <= kinds
    assert ("f4", "unobserved_video") in kinds
    assert exps[0].ice.confidence == 3 and exps[0].confidence_level == "low"
    assert exps[0].supporting_ad_ids == ["1"]
    assert corrections
