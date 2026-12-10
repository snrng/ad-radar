"""Pydantic schemas for AdRadar.

Every piece of information carries a provenance label so the report can keep
directly observed data, calculated metrics, AI classifications, inferred
interpretations and hypotheses apart.
"""
from __future__ import annotations

from datetime import date, datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

UNKNOWN = "unknown"


class Provenance(str, Enum):
    OBSERVED = "observed"            # copied from the ad / ad library as-is
    CALCULATED = "calculated"        # deterministic Pandas computation
    AI_CLASSIFIED = "ai_classified"  # LLM (or rule-based) label from a fixed taxonomy
    INFERRED = "inferred"            # strategic interpretation, may be wrong
    HYPOTHESIS = "hypothesis"        # testable growth idea, not a fact
    VERIFIED_OUTCOME = "verified_outcome"  # only from the user's own experiments


class AdStatus(str, Enum):
    ACTIVE = "active"
    INACTIVE = "inactive"
    UNKNOWN = "unknown"


class AnalysisMode(str, Enum):
    """MVP modes. Active-ads, period comparison and trend modes are future work
    (one snapshot cannot support trend claims)."""
    NEW_ADS = "new_ads"                              # creatives launched inside the window
    COMPETITOR_COMPARISON = "competitor_comparison"  # new or verifiably active in the window


# --------------------------------------------------------------------------
# Ad records
# --------------------------------------------------------------------------
class AdRecord(BaseModel):
    """One advertisement as observed. All fields except IDs are optional:
    a missing value means 'not observed', never 'zero' or 'none'."""

    ad_id: str
    advertiser: str
    brand: Optional[str] = None
    platform: str = "meta"
    ad_url: Optional[str] = None
    launch_date: Optional[date] = None
    end_date: Optional[date] = None
    status: AdStatus = AdStatus.UNKNOWN
    observation_date: Optional[date] = None
    market: Optional[str] = None
    language: Optional[str] = None
    ad_format: Optional[str] = None       # single_image | video | carousel | text | ...
    media_type: Optional[str] = None      # image | video | mixed | none
    video_duration_s: Optional[float] = None
    landing_page_url: Optional[str] = None
    ad_text: Optional[str] = None
    headline: Optional[str] = None
    description: Optional[str] = None
    cta: Optional[str] = None
    media_refs: list[str] = Field(default_factory=list)
    # Human observation of visual / video content. Only what someone actually
    # saw. Video hooks are classified ONLY when this or a transcript exists.
    visual_notes: Optional[str] = None
    first_3s_notes: Optional[str] = None
    transcript: Optional[str] = None
    # Human labels collected alongside the ad (e.g. hook type, blind re-tag).
    # Used ONLY for evaluation; never sent to the classifier.
    manual_labels: dict[str, str] = Field(default_factory=dict)
    # Unmapped columns from the import, kept for traceability.
    extra: dict[str, str] = Field(default_factory=dict)
    # Source tracking
    source: str = "manual_import"
    source_file: Optional[str] = None
    collected_at: Optional[date] = None
    is_synthetic: bool = False

    @field_validator("advertiser", "ad_id")
    @classmethod
    def _strip(cls, v: str) -> str:
        v = (v or "").strip()
        if not v:
            raise ValueError("must not be empty")
        return v

    @model_validator(mode="after")
    def _dates(self) -> "AdRecord":
        if self.launch_date and self.end_date and self.end_date < self.launch_date:
            raise ValueError(f"end_date {self.end_date} is before launch_date {self.launch_date}")
        return self

    def accessible_inputs(self) -> list[str]:
        """Which content the analysis is allowed to rely on."""
        out = []
        if self.ad_text or self.headline or self.description:
            out.append("copy")
        if self.cta:
            out.append("cta")
        if self.visual_notes:
            out.append("visual_notes")
        if self.first_3s_notes:
            out.append("first_3s_notes")
        if self.transcript:
            out.append("transcript")
        return out

    def video_content_observed(self) -> bool:
        return bool(self.first_3s_notes or self.transcript or self.visual_notes)


# --------------------------------------------------------------------------
# Creative analysis (AI-classified)
# --------------------------------------------------------------------------
class EvidenceSource(str, Enum):
    OBSERVED = "observed"                    # metadata read from the ad library
    MODEL_FROM_FRAMES = "model_from_frames"  # model looked at screenshots / keyframes / image
    MODEL_FROM_VIDEO = "model_from_video"    # model looked at the full video (optional backend)
    MODEL_FROM_TEXT = "model_from_text"      # model saw copy + notes only
    RULE_BASED = "rule_based"                # offline keyword baseline
    HUMAN_VERIFIED = "human_verified"        # label checked / set by a person


class CreativeAnalysis(BaseModel):
    """Structured creative attributes. Category fields are constrained to the
    active taxonomy at classification time (see taxonomy.build_output_model)."""

    ad_id: str
    method: str = "llm"  # llm | rule_based | manual
    model: Optional[str] = None
    analysis_inputs: list[str] = Field(default_factory=list)

    opening_hook: str = UNKNOWN              # quoted/paraphrased from accessible content
    hook_category: str = UNKNOWN
    creative_concept: str = UNKNOWN
    creative_theme: str = UNKNOWN
    visual_style: str = UNKNOWN
    narrative_structure: str = UNKNOWN
    primary_message: str = UNKNOWN
    secondary_messages: list[str] = Field(default_factory=list)
    messaging_themes: list[str] = Field(default_factory=list)
    value_proposition: str = UNKNOWN
    product_benefits: list[str] = Field(default_factory=list)
    pain_points: list[str] = Field(default_factory=list)
    emotional_appeal: str = UNKNOWN
    persuasion_techniques: list[str] = Field(default_factory=list)
    offer_type: str = "none_observed"
    urgency_scarcity: bool = False
    social_proof: bool = False
    target_audience_hypothesis: str = UNKNOWN   # INFERRED, never observed
    localization_notes: str = UNKNOWN
    demo_approach: str = UNKNOWN
    differentiation_notes: str = UNKNOWN
    # labels for custom taxonomy dimensions not modelled above
    extra_labels: dict[str, Any] = Field(default_factory=dict)
    confidence: float = Field(0.5, ge=0, le=1)
    rationale: str = ""

    provenance: Provenance = Provenance.AI_CLASSIFIED
    evidence_source: EvidenceSource = EvidenceSource.MODEL_FROM_TEXT
    # original model labels for fields a human overrode (kept for evaluation)
    model_labels: dict[str, Any] = Field(default_factory=dict)


# --------------------------------------------------------------------------
# Analysis configuration
# --------------------------------------------------------------------------
class AnalysisConfig(BaseModel):
    competitors: list[str] = Field(default_factory=list)  # empty = all in dataset
    industry: str = "generic"
    start_date: date
    end_date: date
    market: Optional[str] = None
    platform: Optional[str] = None
    mode: AnalysisMode = AnalysisMode.COMPETITOR_COMPARISON
    focal_brand: Optional[str] = None
    max_ads_per_competitor: Optional[int] = None
    taxonomy: str = "default"
    use_llm: bool = True
    labels_path: Optional[str] = None    # human labels (eval/labels.json or .csv): checked ads become human_verified
    media_dir: Optional[str] = None      # folder with images / videos named in media_refs
    use_media: bool = True               # route creatives by format and send media to the multimodal agent
    transcribe_audio: bool = True        # local Whisper if installed
    min_sample_size: int = 5  # below this, findings are flagged insufficient

    @model_validator(mode="after")
    def _check(self) -> "AnalysisConfig":
        if self.end_date < self.start_date:
            raise ValueError("end_date must be on or after start_date")
        return self


# --------------------------------------------------------------------------
# Findings, experiments, verification
# --------------------------------------------------------------------------
class Finding(BaseModel):
    statement: str
    provenance: Provenance
    supporting_ad_ids: list[str] = Field(default_factory=list)
    metric_refs: list[str] = Field(default_factory=list)
    evidence_level: str = "moderate"  # strong | moderate | weak | insufficient


class CompetitorProfile(BaseModel):
    advertiser: str
    summary: str
    distinctive_traits: list[str] = Field(default_factory=list)
    findings: list[Finding] = Field(default_factory=list)


class ICEScore(BaseModel):
    impact: int = Field(ge=1, le=10)
    impact_why: str
    confidence: int = Field(ge=1, le=10)
    confidence_why: str
    ease: int = Field(ge=1, le=10)
    ease_why: str

    @property
    def score(self) -> float:
        return round((self.impact * self.confidence * self.ease) / 10.0, 1)


class Experiment(BaseModel):
    exp_id: str = ""
    title: str
    opportunity_type: str  # creative_testing | hook | messaging | value_prop | format | localization | promo | landing_page | audience
    supporting_observations: list[str]
    supporting_ad_ids: list[str]
    growth_opportunity: str
    hypothesis: str
    control_variant: str
    treatment_variant: str
    variable_tested: str
    target_audience_hypothesis: str
    primary_kpi: str
    secondary_kpi: str
    guardrail_metric: str
    expected_learning: str
    assumptions: list[str]
    risks: list[str]
    confidence_level: str  # low | medium | high
    ice: ICEScore
    provenance: Provenance = Provenance.HYPOTHESIS
    generated_by: str = "llm"
    # who set each ICE component: "llm_draft" until a person overrides it
    impact_set_by: str = "llm_draft"
    ease_set_by: str = "llm_draft"

    @property
    def priority_score(self) -> float:
        return self.ice.score


class VerificationIssue(BaseModel):
    severity: str  # error | warning | info
    kind: str      # unsupported_claim | unknown_ad_id | number_mismatch | performance_claim | overconfidence | unobserved_video | insufficient_evidence | llm_overclaim
    location: str
    message: str
    excerpt: str = ""


class IngestReport(BaseModel):
    rows_read: int = 0
    rows_valid: int = 0
    rows_rejected: int = 0
    rejections: list[dict[str, Any]] = Field(default_factory=list)
    exact_duplicates_removed: int = 0
    creative_groups: int = 0
    variants_detected: int = 0
    synthetic_rows: int = 0
    sources: dict[str, int] = Field(default_factory=dict)


class RunMeta(BaseModel):
    run_at: datetime
    adradar_version: str
    llm_model: Optional[str]
    classification_method: str
    taxonomy: str
    taxonomy_version: str
