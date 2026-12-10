"""Human labels: the evaluation ground truth and the 'human_verified' layer.

Accepted formats
* JSON: {"<ad_id>": {"hook_category": "...", "creative_concept": "..."}, ...}
  or a list of {"ad_id": ..., <field>: ...}
* CSV: ad_id column + one column per labelled field (optional 'labeler').
* Label columns inside the ad import itself (e.g. 'Hook type'), via
  AdRecord.manual_labels.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import pandas as pd

from adradar.textio import read_text, text_buffer

from adradar.processing.ingest import normalize_label
from adradar.schemas import AdRecord, CreativeAnalysis, EvidenceSource

LABEL_FIELDS = ("hook_category", "creative_concept", "emotional_appeal", "offer_type", "visual_style",
                "narrative_structure")


def load_labels(path: Optional[str], ads: Optional[list[AdRecord]] = None) -> dict[str, dict[str, str]]:
    labels: dict[str, dict[str, str]] = {}
    for a in ads or []:
        d = {k: v for k, v in a.manual_labels.items() if k in LABEL_FIELDS}
        if d:
            labels[a.ad_id] = d
    if path:
        p = Path(path)
        if p.suffix.lower() == ".json":
            data = json.loads(read_text(p))
            items = data.items() if isinstance(data, dict) else ((r["ad_id"], r) for r in data)
            for ad_id, row in items:
                labels.setdefault(str(ad_id), {}).update(
                    {k: normalize_label(v) for k, v in row.items() if k in LABEL_FIELDS and v})
        else:
            df = pd.read_csv(text_buffer(p), dtype=str).fillna("")
            for r in df.to_dict(orient="records"):
                labels.setdefault(str(r["ad_id"]), {}).update(
                    {k: normalize_label(v) for k, v in r.items() if k in LABEL_FIELDS and v})
    return labels


def apply_human_labels(analyses: list[CreativeAnalysis], labels: dict[str, dict[str, str]],
                       group_of: Optional[dict[str, str]] = None) -> int:
    """Override model labels with human ones; keep the model's in model_labels.
    A label on any ad of a creative group applies to the group's representative."""
    by_group: dict[str, dict[str, str]] = {}
    if group_of:
        for ad_id, lab in labels.items():
            if ad_id in group_of:
                by_group.setdefault(group_of[ad_id], {}).update(lab)
    n = 0
    for ca in analyses:
        lab = labels.get(ca.ad_id) or (by_group.get(group_of.get(ca.ad_id)) if group_of else None)
        if not lab:
            continue
        for k, v in lab.items():
            if hasattr(ca, k):
                ca.model_labels[k] = getattr(ca, k)
                setattr(ca, k, v)
        ca.evidence_source = EvidenceSource.HUMAN_VERIFIED
        n += 1
    return n
