"""Verification Agent.

Deterministic checks that every finding and experiment is consistent with
the ad records and calculated metrics. It flags issues and applies a small
set of safe auto-corrections (capping confidence), logging each one.
"""
from __future__ import annotations

import re
from typing import Iterable

import pandas as pd

from adradar.schemas import Experiment, Finding, VerificationIssue

PERFORMANCE_PATTERNS = [
    r"\b(best|top|high|strong|well)[- ]perform\w*",
    r"\bperform(s|ed|ing)? (best|better|well|strongly)\b",
    r"\bmost effective\b", r"\b(is|are) (effective|working|winning)\b", r"\bwinning (ad|creative|hook|concept)s?\b",
    r"\bworks? (best|well)\b", r"\bproven (to|winner|concept)\b", r"\bsuccessful (ad|creative|campaign)s?\b",
    r"\b(their|competitor'?s?|its) (spend|budget|impressions|reach|ctr|cpi|roas|cvr|conversion rate)\b",
    r"\b(spends?|spending) (heavily|more|less|\$)", r"\bmillions? of impressions\b",
    r"\b(long[- ]running|longevity|ran for \d+ days).{0,60}\b(work|effective|success|perform|profitable)",
    r"\btarget(s|ed|ing) (women|men|users aged|ages|\d{2}-\d{2})\b",
]
OVERCONFIDENCE = [r"\bproves?\b", r"\bclearly (shows|demonstrates)\b", r"\bdefinitely\b", r"\bcertainly\b",
                  r"\bguarantee[sd]?\b", r"\bwill (definitely|certainly|surely)\b", r"\bundoubtedly\b"]
NEW_TO_MARKET = [r"\bnew to the market\b", r"\bfirst (ever|time in the (market|category))\b", r"\bnever (been )?(done|used) before\b", r"\bpioneer(s|ed|ing)?\b"]
VIDEO_CLAIMS = [r"\bopening (scene|shot)\b", r"\bfirst (3|three) seconds\b", r"\bvoice[- ]?over\b", r"\bmusic\b", r"\baudio\b",
                r"\bfootage\b", r"\bon[- ]screen\b", r"\banimation shows\b"]
PCT_RE = re.compile(r"(?<![\w.])(\d{1,3}(?:\.\d+)?)\s?%")


def _scan(text: str, patterns: Iterable[str]) -> list[str]:
    hits = []
    for p in patterns:
        m = re.search(p, text, flags=re.I)
        if m:
            hits.append(m.group(0))
    return hits


METHOD_THRESHOLDS = {5.0, 20.0}


def allowed_percentages(tables: dict) -> set[float]:
    vals: set[float] = set()

    def add_series(s):
        for v in pd.to_numeric(s, errors="coerce").dropna():
            vals.add(round(float(v), 1))

    def walk(obj):
        if isinstance(obj, pd.DataFrame):
            for c in obj.columns:
                if c.startswith("share") or c.endswith("share") or c in ("unique_creative_ratio", "hook_entropy", "concept_entropy"):
                    add_series(obj[c] * 100)
                if c in ("pp_change", "pct_change", "pct_change_share"):
                    add_series(obj[c]); add_series(obj[c].abs())
        elif isinstance(obj, dict):
            for v in obj.values():
                walk(v)
    walk(tables)
    # method thresholds the report itself states (prominent >= 20%, under-represented <= 5%)
    vals.update(METHOD_THRESHOLDS)
    return vals


def _pct_ok(p: float, allowed: set[float], tol: float = 1.0) -> bool:
    return any(abs(p - a) <= tol for a in allowed)


def check_text(text: str, location: str, ad_ids: list[str], known_ids: set[str], video_ok_ids: set[str],
               allowed_pcts: set[float], require_ids: bool) -> list[VerificationIssue]:
    issues: list[VerificationIssue] = []
    for h in _scan(text, PERFORMANCE_PATTERNS):
        issues.append(VerificationIssue(severity="error", kind="performance_claim", location=location,
                                        message="Claims performance, spend, reach or targeting that ad library data cannot show.", excerpt=h))
    for h in _scan(text, OVERCONFIDENCE):
        issues.append(VerificationIssue(severity="warning", kind="overconfidence", location=location,
                                        message="Overconfident wording for observational evidence.", excerpt=h))
    for h in _scan(text, NEW_TO_MARKET):
        issues.append(VerificationIssue(severity="warning", kind="new_to_market_claim", location=location,
                                        message="First observation in the dataset is not proof something is new to the market.", excerpt=h))
    vids = _scan(text, VIDEO_CLAIMS)
    if vids and not (set(ad_ids) & video_ok_ids):
        issues.append(VerificationIssue(severity="warning", kind="unobserved_video", location=location,
                                        message="Describes video/audio content but none of the cited ads has observation notes or a transcript.", excerpt=vids[0]))
    bad = [i for i in ad_ids if i not in known_ids]
    if bad:
        issues.append(VerificationIssue(severity="error", kind="unknown_ad_id", location=location,
                                        message=f"Cites ad ids not in the dataset: {', '.join(bad[:5])}"))
    if require_ids and not ad_ids:
        issues.append(VerificationIssue(severity="warning", kind="unsupported_claim", location=location,
                                        message="No supporting ad ids cited."))
    for m in PCT_RE.finditer(text):
        p = float(m.group(1))
        if not _pct_ok(p, allowed_pcts):
            issues.append(VerificationIssue(severity="warning", kind="number_mismatch", location=location,
                                            message=f"{m.group(0)} does not match any calculated share or change.", excerpt=text[max(0, m.start() - 40): m.end() + 10]))
    return issues


def verify(findings: list[tuple[str, Finding]], experiments: list[Experiment], frame: pd.DataFrame,
           tables: dict) -> tuple[list[VerificationIssue], list[str]]:
    known = set(frame["ad_id"])
    has_obs = frame[["first_3s_notes", "transcript", "visual_notes"]].notna().any(axis=1)
    if "media_visuals" in frame:
        has_obs = has_obs | frame["media_visuals"].fillna(False).astype(bool)
    video_ok = set(frame[has_obs]["ad_id"])
    allowed = allowed_percentages(tables)
    issues: list[VerificationIssue] = []
    corrections: list[str] = []

    for loc, f in findings:
        need_ids = f.provenance.value in ("ai_classified", "inferred") and not f.metric_refs
        issues += check_text(f.statement, loc, f.supporting_ad_ids, known, video_ok, allowed, need_ids)

    for i, e in enumerate(experiments, start=1):
        loc = f"experiment {i}: {e.title[:60]}"
        text = " ".join([e.title, e.growth_opportunity, e.hypothesis, e.expected_learning, *e.supporting_observations])
        issues += check_text(text, loc, e.supporting_ad_ids, known, video_ok, allowed, require_ids=True)
        # Evidence strength cap: few supporting ads -> confidence cannot be high
        n_valid = len([x for x in e.supporting_ad_ids if x in known])
        cap = 3 if n_valid < 2 else 5 if n_valid < 4 else 7
        if e.ice.confidence > cap:
            corrections.append(f"{loc}: ICE confidence {e.ice.confidence} -> {cap} ({n_valid} valid supporting ads).")
            e.ice.confidence = cap
            e.ice.confidence_why += f" [Capped at {cap} by verification: {n_valid} supporting ads.]"
        lvl = "low" if e.ice.confidence <= 3 else "medium" if e.ice.confidence <= 6 else "high"
        if e.confidence_level != lvl:
            corrections.append(f"{loc}: confidence level '{e.confidence_level}' -> '{lvl}' to match ICE confidence.")
            e.confidence_level = lvl
        # drop ids that do not exist so the report never links to phantom ads
        if any(x not in known for x in e.supporting_ad_ids):
            e.supporting_ad_ids = [x for x in e.supporting_ad_ids if x in known]
            corrections.append(f"{loc}: removed unknown ad ids from evidence list.")
    return issues, corrections


# --------------------------------------------------------------------------
# LLM overclaim pass (judgment the regex checks cannot make)
# --------------------------------------------------------------------------
from pydantic import BaseModel, Field  # noqa: E402


class OverclaimFlag(BaseModel):
    statement_number: int
    problem: str
    safer_wording: str


class OverclaimReview(BaseModel):
    flags: list[OverclaimFlag] = Field(default_factory=list)


def llm_overclaim_review(findings: list[tuple[str, Finding]], experiments: list[Experiment], pack: dict,
                         call=None) -> list[VerificationIssue]:
    """One structured LLM pass over every statement. Adds warnings only; it
    never edits text, so a reviewer decides what to change."""
    import json
    from adradar.llm import load_prompt, structured_call
    call = call or structured_call
    items = [(loc, f.statement, f.supporting_ad_ids) for loc, f in findings]
    items += [(f"experiment {e.exp_id or i}", f"{e.title}. {e.hypothesis}", e.supporting_ad_ids)
              for i, e in enumerate(experiments, 1)]
    if not items:
        return []
    lines = [f"{k}. [{loc}] {text} (ads: {', '.join(ids) or 'none'})" for k, (loc, text, ids) in enumerate(items, 1)]
    user = "STATEMENTS\n" + "\n".join(lines) + "\n\nEVIDENCE PACK\n" + json.dumps(pack, ensure_ascii=False, default=str)
    review = call(load_prompt("overclaim_review_system"), user, OverclaimReview, max_tokens=8000)
    out = []
    for fl in review.flags:
        if not 1 <= fl.statement_number <= len(items):
            continue
        loc, text, _ = items[fl.statement_number - 1]
        out.append(VerificationIssue(severity="warning", kind="llm_overclaim", location=loc,
                                     message=f"{fl.problem} Safer: {fl.safer_wording}", excerpt=text[:200]))
    return out
