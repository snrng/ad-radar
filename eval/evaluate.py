"""Evaluation harness for AdRadar.

Measures, against human (or synthetic ground-truth) labels:
  * classification agreement per field (accuracy + Cohen's kappa)
  * classification consistency (same classifier run twice; useful for the LLM)
  * structured-output validity (share of ads that produced a schema-valid result)
  * duplicate / variant detection (pairwise precision, recall, F1)
  * quantitative accuracy (pipeline shares vs an independent recount)

Usage:
  python eval/evaluate.py data/demo_synthetic_ads.csv eval/demo_synthetic_labels.csv \
      --taxonomy mobile_puzzle_games [--llm] [--repeat 2] --out eval/results_demo.md
"""
from __future__ import annotations

import argparse
import contextlib
import itertools
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from adradar.analysis.classify import LLMClassifier, RuleClassifier, classify_all  # noqa: E402
from adradar.processing.ingest import ads_to_frame, load_ads  # noqa: E402
from adradar.textio import text_buffer  # noqa: E402
from adradar.llm import cache_disabled, llm_available, set_provider  # noqa: E402
from adradar.metrics.tables import ALL, build_analysis_frame, distribution  # noqa: E402
from adradar.processing.clean import assign_creative_groups, remove_exact_duplicates  # noqa: E402
from adradar.analysis.taxonomy import load_taxonomy  # noqa: E402

FIELDS = ["hook_category", "creative_concept", "emotional_appeal", "offer_type"]


def cohen_kappa(a: list, b: list) -> float | None:
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb.get(k, 0) for k in ca) / (n * n)
    return round((po - pe) / (1 - pe), 3) if pe < 1 else None


def pairwise_prf(pred: dict, true: dict) -> tuple[float, float, float]:
    ids = sorted(set(pred) & set(true))
    tp = fp = fn = 0
    for i, j in itertools.combinations(ids, 2):
        p, t = pred[i] == pred[j], true[i] == true[j]
        tp += p and t; fp += p and not t; fn += t and not p
    prec = tp / (tp + fp) if tp + fp else 1.0
    rec = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return round(prec, 3), round(rec, 3), round(f1, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ads")
    ap.add_argument("labels", nargs="?", help="labels CSV; omit to use label columns in the ads file (e.g. 'Hook type', 'Re-tag')")
    ap.add_argument("--taxonomy", default="default")
    ap.add_argument("--llm", action="store_true")
    ap.add_argument("--provider", choices=["gemini", "claude"], help="LLM provider (default: gemini if its key is set)")
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--media-dir", help="frames / images folder, so the LLM is evaluated on the same inputs as the pipeline")
    ap.add_argument("--out")
    a = ap.parse_args()

    if a.provider:
        set_provider(a.provider)
    tax = load_taxonomy(a.taxonomy)
    ads, _ = load_ads(a.ads)
    if a.labels:
        labels = pd.read_csv(text_buffer(a.labels), dtype=str).set_index("ad_id")
    else:
        labels = pd.DataFrame([{"ad_id": x.ad_id, **x.manual_labels, "labeler": "in-sheet labels"} for x in ads if x.manual_labels])
        if labels.empty:
            sys.exit("No labels file given and no label columns (e.g. 'Hook type') found in the ads file.")
        labels = labels.drop_duplicates("ad_id").set_index("ad_id")
    # one record per ad id (re-observations of the same ad are not separate ads)
    ads = list({x.ad_id: x for x in ads if x.ad_id in labels.index}.values())
    media = {}
    if a.media_dir:
        from adradar.analysis.media import prepare_media
        media = {x.ad_id: prepare_media(x, Path(a.media_dir), transcribe=False) for x in ads}
    classifiers = [RuleClassifier(tax)]
    if a.llm:
        if not llm_available():
            sys.exit("--llm requested but no GEMINI_API_KEY or ANTHROPIC_API_KEY")
        classifiers.append(LLMClassifier(tax))

    lines = [f"# AdRadar evaluation\n", f"- Ads evaluated: {len(ads)}", f"- Labels: `{a.labels}` (labeler: {', '.join(labels.get('labeler', pd.Series(['?'])).dropna().unique())})",
             f"- Taxonomy: {tax.name} v{tax.version}",
             f"- Inputs: {'frames/images from ' + a.media_dir if media else 'copy and notes only'}. Labels are compared with the model's own output, before any human override.\n"]

    if "hook_category_retag" in labels.columns:
        both = labels.dropna(subset=["hook_category", "hook_category_retag"])
        t, r = both["hook_category"].tolist(), both["hook_category_retag"].tolist()
        if t:
            agree = sum(x == y for x, y in zip(t, r)) / len(t)
            lines.append(f"## Human consistency (first tag vs blind re-tag)\n\n{len(t)} ads: agreement {agree:.0%}, Cohen's kappa {cohen_kappa(t, r)}. "
                         "This is the ceiling to compare the classifier against.\n")
        unknown = sorted(set(labels["hook_category"].dropna()) - set(tax.values("hook_category")))
        if unknown:
            lines.append(f"> Label values not in the taxonomy (count as disagreements): {', '.join(unknown)}\n")

    for clf in classifiers:
        runs = []
        for r in range(a.repeat if clf.name == "llm" else 1):
            # run 1 may reuse cached answers; later runs must be fresh calls to measure consistency
            with (cache_disabled() if r > 0 else contextlib.nullcontext()):
                res, fails = classify_all(ads, clf, media=media or None)
            runs.append(({c.ad_id: c for c in res}, fails))
        res0, fails0 = runs[0]
        lines.append(f"## Classifier: {clf.name}\n")
        lines.append(f"- Structured output validity: {len(res0)}/{len(ads)} ({len(res0) / max(len(ads), 1):.0%}); failures: {len(fails0)}")
        lines.append("\n| Field | Labelled ads | Accuracy | Cohen's kappa |\n|---|---|---|---|")
        for f in FIELDS:
            if f not in labels.columns:
                continue
            ids = [i for i in labels.index if pd.notna(labels.at[i, f]) and i in res0]
            t = [labels.at[i, f] for i in ids]
            p = [getattr(res0[i], f) for i in ids]
            if ids:
                acc = sum(x == y for x, y in zip(t, p)) / len(ids)
                lines.append(f"| {f} | {len(ids)} | {acc:.0%} | {cohen_kappa(t, p)} |")
        if len(runs) > 1:
            r1 = runs[1][0]
            lines.append("\n| Field | Run-to-run agreement |\n|---|---|")
            for f in FIELDS:
                ids = [i for i in res0 if i in r1]
                agree = sum(getattr(res0[i], f) == getattr(r1[i], f) for i in ids) / max(len(ids), 1)
                lines.append(f"| {f} | {agree:.0%} |")
        if "hook_category" in labels.columns:
            conf = Counter((labels.at[i, "hook_category"], res0[i].hook_category) for i in labels.index if i in res0
                           and pd.notna(labels.at[i, "hook_category"]) and labels.at[i, "hook_category"] != res0[i].hook_category)
            if conf:
                lines.append("\nMost common hook confusions (true → predicted): " + "; ".join(f"{t} → {p} ({n})" for (t, p), n in conf.most_common(5)))
        lines.append("")

    # dedup / variants
    if "creative_group" in labels.columns:
        df = ads_to_frame(ads)
        df, _ = remove_exact_duplicates(df)
        df = assign_creative_groups(df)
        pred = dict(zip(df["ad_id"], df["creative_group_id"]))
        true = labels["creative_group"].dropna().to_dict()
        p, r, f1 = pairwise_prf(pred, true)
        lines.append(f"## Variant / duplicate detection\n\nPairwise precision {p}, recall {r}, F1 {f1} over {len(set(pred) & set(true))} ads.\n")

    # quantitative accuracy: pipeline share vs independent recount
    df = ads_to_frame(ads)
    df, _ = remove_exact_duplicates(df)
    df = assign_creative_groups(df)
    res0 = list(classify_all(ads, classifiers[0])[0])
    frame = build_analysis_frame(df, res0)
    dist = distribution(frame, "hook_category")
    mism = 0
    for adv, grp in [(ALL, frame)] + list(frame.groupby("advertiser")):
        vals = [v for v in grp["hook_category"] if v not in ("unknown", None)]
        cnt = Counter(vals)
        for v, n in cnt.items():
            row = dist[(dist["advertiser"] == adv) & (dist["value"] == v)]
            if row.empty or int(row["ads"].iloc[0]) != n or abs(float(row["share"].iloc[0]) - round(n / len(vals), 4)) > 1e-9:
                mism += 1
    lines.append(f"## Quantitative accuracy\n\nHook-category counts and shares recomputed independently: {mism} mismatches.\n")
    text = "\n".join(lines)
    print(text)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
