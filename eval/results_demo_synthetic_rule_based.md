# AdRadar evaluation

- Ads evaluated: 41
- Labels: `eval/demo_synthetic_labels.csv` (labeler: synthetic_ground_truth)
- Taxonomy: mobile_puzzle_games v1.0+mobile_puzzle_games@1.0
- Inputs: copy and notes only. Labels are compared with the model's own output, before any human override.

## Classifier: rule_based

- Structured output validity: 41/41 (100%); failures: 0

| Field | Labelled ads | Accuracy | Cohen's kappa |
|---|---|---|---|
| hook_category | 41 | 85% | 0.837 |

Most common hook confusions (true → predicted): near_failure → challenge (3); social_proof → unknown (2); emotional → offer_led (1)

## Variant / duplicate detection

Pairwise precision 1.0, recall 1.0, F1 1.0 over 41 ads.

## Quantitative accuracy

Hook-category counts and shares recomputed independently: 0 mismatches.
