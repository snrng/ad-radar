"""Configurable creative taxonomy.

A taxonomy is a YAML file of dimensions -> values. Industry packs extend the
base taxonomy (``extends: default``) so new industries need a YAML file, not
code changes.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, Field, create_model

from adradar.schemas import UNKNOWN

TAXONOMY_DIR = Path(__file__).resolve().parents[2] / "config" / "taxonomies"


@dataclass
class Dimension:
    name: str
    multi: bool
    description: str
    values: dict[str, dict]  # value -> {description, keywords}

    @property
    def names(self) -> list[str]:
        return list(self.values)


@dataclass
class Taxonomy:
    name: str
    version: str
    dimensions: dict[str, Dimension] = field(default_factory=dict)

    def values(self, dim: str) -> list[str]:
        return self.dimensions[dim].names

    def to_prompt_text(self) -> str:
        lines = []
        for d in self.dimensions.values():
            kind = "multi-label list" if d.multi else "single label"
            lines.append(f"## {d.name} ({kind})")
            if d.description:
                lines.append(d.description)
            for v, meta in d.values.items():
                desc = (meta or {}).get("description", "")
                lines.append(f"- {v}" + (f": {desc}" if desc else ""))
            lines.append("")
        return "\n".join(lines)


def available_taxonomies() -> list[str]:
    return sorted(p.stem for p in TAXONOMY_DIR.glob("*.yaml"))


def _load_raw(name_or_path: str) -> dict:
    p = Path(name_or_path)
    if not p.exists():
        p = TAXONOMY_DIR / f"{name_or_path}.yaml"
    if not p.exists():
        raise FileNotFoundError(f"Taxonomy '{name_or_path}' not found in {TAXONOMY_DIR}")
    return yaml.safe_load(p.read_text(encoding="utf-8")) or {}


def _merge(base: dict, ext: dict) -> dict:
    out = copy.deepcopy(base)
    out["name"] = ext.get("name", out.get("name"))
    out["version"] = f"{base.get('version', '?')}+{ext.get('name')}@{ext.get('version', '?')}"
    for dname, dext in (ext.get("dimensions") or {}).items():
        dbase = out.setdefault("dimensions", {}).setdefault(dname, {"values": {}})
        for k in ("multi", "description"):
            if k in dext:
                dbase[k] = dext[k]
        dbase.setdefault("values", {}).update(dext.get("values") or {})
    return out


def load_taxonomy(name_or_path: str = "default") -> Taxonomy:
    raw = _load_raw(name_or_path)
    if raw.get("extends"):
        raw = _merge(_resolve(raw["extends"]), raw)
    return _to_taxonomy(raw)


def _resolve(name: str) -> dict:
    raw = _load_raw(name)
    if raw.get("extends"):
        raw = _merge(_resolve(raw["extends"]), raw)
    return raw


def _to_taxonomy(raw: dict) -> Taxonomy:
    tax = Taxonomy(name=raw.get("name", "custom"), version=str(raw.get("version", "1")))
    for dname, d in (raw.get("dimensions") or {}).items():
        vals = {k: (v or {}) for k, v in (d.get("values") or {}).items()}
        tax.dimensions[dname] = Dimension(
            name=dname, multi=bool(d.get("multi", False)),
            description=d.get("description", ""), values=vals,
        )
    return tax


def build_output_model(tax: Taxonomy) -> type[BaseModel]:
    """Build a Pydantic model whose category fields are Literal enums of the
    taxonomy, so structured outputs cannot invent categories."""

    def lit(dim: str, extra: tuple[str, ...] = (UNKNOWN,)):
        vals = tuple(dict.fromkeys([*tax.values(dim), *extra]))
        return Literal[vals]  # type: ignore[valid-type]

    fields: dict = {
        "opening_hook": (str, Field(description="Quote or close paraphrase of the opening line/first seconds, ONLY from accessible content. 'unknown' if not accessible.")),
        "primary_message": (str, ...),
        "secondary_messages": (list[str], ...),
        "value_proposition": (str, ...),
        "product_benefits": (list[str], ...),
        "pain_points": (list[str], ...),
        "urgency_scarcity": (bool, ...),
        "social_proof": (bool, ...),
        "creative_theme": (str, Field(description="Short free-text theme, e.g. 'royal castle rescue'.")),
        "target_audience_hypothesis": (str, Field(description="Inferred, hedged audience guess.")),
        "localization_notes": (str, ...),
        "demo_approach": (str, ...),
        "differentiation_notes": (str, ...),
        "confidence": (float, Field(ge=0, le=1)),
        "rationale": (str, Field(description="1-2 sentences citing the exact words/notes used.")),
    }
    for dim, d in tax.dimensions.items():
        if d.multi:
            fields[dim] = (list[lit(dim, ())], ...)
        else:
            extra = (UNKNOWN,) if UNKNOWN not in d.values else ()
            fields[dim] = (lit(dim, extra), ...)
    return create_model("CreativeClassification", **fields)
