"""Creative Analysis Agent.

Two interchangeable classifiers produce the same CreativeAnalysis schema:
* ``MultimodalClassifier`` - Claude structured outputs constrained to the
  taxonomy. Sees the ad's image, carousel cards or video keyframes plus the
  audio transcript when media is available (see media.py), otherwise copy and
  human observation notes (text fallback).
* ``RuleClassifier`` - deterministic keyword matcher over text. Used offline,
  in tests, and as a baseline in the evaluation.

Both obey the same integrity rules: no visual/video attributes unless frames
or observation notes were actually available, and ``unknown`` rather than a guess.
"""
from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Optional

from adradar.llm import current_model, is_cached, llm_available, load_prompt, structured_call
from adradar.analysis.media import MediaBundle, content_blocks
from adradar.schemas import UNKNOWN, AdRecord, CreativeAnalysis, EvidenceSource
from adradar.analysis.taxonomy import Taxonomy, build_output_model

VISUAL_DIMS = ("visual_style", "narrative_structure")


def ad_payload(ad: AdRecord, media: Optional[MediaBundle] = None) -> dict:
    keys = ["ad_id", "advertiser", "brand", "platform", "ad_format", "media_type", "video_duration_s",
            "market", "language", "headline", "ad_text", "description", "cta", "landing_page_url",
            "visual_notes", "first_3s_notes", "transcript"]
    d = {k: getattr(ad, k) for k in keys if getattr(ad, k) not in (None, "", [])}
    d["accessible_inputs"] = ad.accessible_inputs() + (media.inputs() if media else [])
    if media and media.route != "text_only":
        d["creative_route"] = media.route
        d["images_attached"] = [f.label for f in media.frames]
        if media.audio_transcript and media.audio_source != "column":
            d["audio_transcript"] = media.audio_transcript
        if media.route == "video" and not media.audio_transcript:
            d["audio_note"] = "Audio was NOT analysed. Do not describe voiceover, music or sound."
        if media.notes:
            d["processing_notes"] = media.notes
    elif ad.media_type in ("video", "mixed") and not ad.video_content_observed():
        d["note"] = "Video content was NOT accessible. Do not describe scenes, audio or visuals."
    return d


def _visual_evidence(ad: AdRecord, media: Optional[MediaBundle]) -> bool:
    return bool(ad.visual_notes or ad.first_3s_notes or ad.transcript or (media and media.has_visuals))


def enforce_integrity(ca: CreativeAnalysis, ad: AdRecord, media: Optional[MediaBundle] = None) -> CreativeAnalysis:
    """Post-hoc guardrails applied to every classifier's output."""
    if not _visual_evidence(ad, media):
        for dim in VISUAL_DIMS:
            setattr(ca, dim, UNKNOWN)
    hook_seen = bool(ad.first_3s_notes or (media and media.covers_hook))
    is_video = ad.media_type in ("video", "mixed") or (media and media.route == "video")
    if is_video and not hook_seen and ca.opening_hook != UNKNOWN and not ca.opening_hook.lower().startswith("(copy)"):
        # we may only quote copy, not claim the video's opening
        ca.opening_hook = f"(copy) {ca.opening_hook}"
    inputs = ad.accessible_inputs() + (media.inputs() if media else [])
    if not inputs:
        for f in ("hook_category", "creative_concept", "emotional_appeal"):
            setattr(ca, f, UNKNOWN)
        ca.confidence = 0.0
    ca.analysis_inputs = inputs
    return ca


# --------------------------------------------------------------------------
class RuleClassifier:
    name = "rule_based"

    def __init__(self, taxonomy: Taxonomy):
        self.tax = taxonomy

    @staticmethod
    def _score(text: str, keywords: list[str]) -> int:
        score = 0
        for kw in keywords or []:
            kw = str(kw).lower()
            if len(kw) <= 2 and not kw.isalnum():
                score += text.count(kw) > 0
            elif re.search(r"(?<!\w)" + re.escape(kw) + r"(?!\w)", text):
                score += 1 + (" " in kw)  # multi-word phrases are stronger
        return score

    def _pick(self, dim: str, text: str) -> list[tuple[str, int]]:
        d = self.tax.dimensions[dim]
        scored = [(v, self._score(text, (meta or {}).get("keywords", []))) for v, meta in d.values.items()]
        return sorted([s for s in scored if s[1] > 0], key=lambda x: -x[1])

    @staticmethod
    def _set(ca: CreativeAnalysis, dim: str, val) -> None:
        if dim in CreativeAnalysis.model_fields:
            setattr(ca, dim, val)
        else:
            ca.extra_labels[dim] = val

    def classify(self, ad: AdRecord, media: Optional[MediaBundle] = None) -> CreativeAnalysis:
        # Text-only baseline: media frames are ignored, an audio transcript is used as text.
        # CTA buttons ("Install now") are platform presets, so they are not scored as persuasion
        copy_text = " ".join(filter(None, [ad.headline, ad.ad_text, ad.description])).lower()
        audio = media.audio_transcript if media and media.audio_source not in (None, "none", "column") else None
        obs_text = " ".join(filter(None, [ad.first_3s_notes, ad.visual_notes, ad.transcript, audio])).lower()
        text = f"{copy_text} {obs_text}"
        ca = CreativeAnalysis(ad_id=ad.ad_id, method=self.name)
        hits_total = 0
        for dim, d in self.tax.dimensions.items():
            src = obs_text if dim in VISUAL_DIMS else text
            picks = self._pick(dim, src)
            hits_total += bool(picks)
            if d.multi:
                vals = [v for v, _ in picks[:3]]
                if not vals and "none_observed" in d.values:
                    vals = ["none_observed"]
                self._set(ca, dim, vals)
            else:
                default = "none_observed" if "none_observed" in d.values else UNKNOWN
                self._set(ca, dim, picks[0][0] if picks else default)
        first = (ad.first_3s_notes or (ad.headline or ad.ad_text or "").split("\n")[0]).strip()
        ca.opening_hook = first[:160] if first else UNKNOWN
        ca.primary_message = (ad.headline or (ad.ad_text or "")[:120] or UNKNOWN).strip()
        ca.urgency_scarcity = "scarcity_urgency" in ca.persuasion_techniques
        ca.social_proof = "social_proof" in ca.persuasion_techniques
        ca.confidence = round(min(0.6, 0.15 + 0.06 * hits_total), 2)
        ca.rationale = "Keyword match against taxonomy (rule-based baseline)."
        ca.evidence_source = EvidenceSource.RULE_BASED
        ca = enforce_integrity(ca, ad, None)  # frames were not looked at
        if audio:
            ca.analysis_inputs.append(f"audio_transcript[{media.audio_source}]")
        return ca


# --------------------------------------------------------------------------
class MultimodalClassifier:
    """Multimodal AI Agent: one LLM call (Gemini or Claude) per ad with images + text."""
    name = "llm"

    def __init__(self, taxonomy: Taxonomy, model: Optional[str] = None, call: Callable = structured_call):
        self.tax = taxonomy
        self.model = model or current_model()
        self.output_model = build_output_model(taxonomy)
        self.system = load_prompt("creative_analysis_system").replace("{taxonomy}", taxonomy.to_prompt_text())
        self._call = call

    def request(self, ad: AdRecord, media: Optional[MediaBundle] = None):
        text = "AD RECORD\n" + json.dumps(ad_payload(ad, media), ensure_ascii=False, indent=2, default=str)
        if media and media.frames:
            return [{"type": "text", "text": text + "\n\nCREATIVE (images in order):"}, *content_blocks(media)]
        return text

    def is_cached(self, ad: AdRecord, media: Optional[MediaBundle] = None) -> bool:
        """True when this creative's answer is already saved (no API call needed)."""
        return is_cached(self.system, self.request(ad, media), self.output_model, model=self.model)

    def classify(self, ad: AdRecord, media: Optional[MediaBundle] = None) -> CreativeAnalysis:
        user = self.request(ad, media)
        out = self._call(self.system, user, self.output_model, model=self.model, max_tokens=4000)
        data = out.model_dump()
        known = {k: v for k, v in data.items() if k in CreativeAnalysis.model_fields}
        extra = {k: v for k, v in data.items() if k not in CreativeAnalysis.model_fields}
        method = "llm_multimodal" if media and media.frames else "llm_text"
        src = "model_from_frames" if media and media.frames else "model_from_text"
        ca = CreativeAnalysis(ad_id=ad.ad_id, method=method, model=self.model, extra_labels=extra,
                              evidence_source=src, **known)
        return enforce_integrity(ca, ad, media)


LLMClassifier = MultimodalClassifier  # backwards-compatible name


def get_classifier(taxonomy: Taxonomy, use_llm: bool = True):
    if use_llm and llm_available():
        return MultimodalClassifier(taxonomy)
    return RuleClassifier(taxonomy)


def classify_all(ads: list[AdRecord], classifier, workers: int = 4,
                 progress: Optional[Callable[[int, int], None]] = None,
                 media: Optional[dict[str, MediaBundle]] = None) -> tuple[list[CreativeAnalysis], list[dict]]:
    """Classify ads. Failures are recorded, never silently filled in."""
    results: dict[str, CreativeAnalysis] = {}
    failures: list[dict] = []
    done = 0

    def run(ad):
        try:
            return ad.ad_id, classifier.classify(ad, (media or {}).get(ad.ad_id)), None
        except Exception as e:  # noqa: BLE001 - recorded in report
            return ad.ad_id, None, f"{type(e).__name__}: {e}"

    n = len(ads)
    with ThreadPoolExecutor(max_workers=workers if classifier.name == "llm" else 1) as ex:
        for ad_id, ca, err in ex.map(run, ads):
            done += 1
            if ca:
                results[ad_id] = ca
            else:
                failures.append({"ad_id": ad_id, "error": err})
            if progress:
                progress(done, n)
    return [results[a.ad_id] for a in ads if a.ad_id in results], failures
