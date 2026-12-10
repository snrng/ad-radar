# AdRadar

**AI competitive ad intelligence: collects competitors' new Meta ads, tags creatives with Gemini, and reports trends for UA teams.**

> **Work in progress.** The code is complete and tested. The Gemini analysis of the first real dataset (Royal Match, Toon Blast and Match Factory!, Germany, November 2026) is still running on the free tier, a few ads a day. The final report, the collected data and the accuracy evaluation against hand labels will be added when it finishes. Until then, you can try the full pipeline on the synthetic demo data (see Quick start).

AdRadar collects competitor ads from the Meta Ad Library, screenshots each video at fixed timestamps, classifies every creative against a configurable taxonomy with Gemini (default) or Claude, measures patterns with deterministic Pandas code, and turns the evidence into a ranked backlog of creative experiments. Every claim in the report is labelled *observed*, *calculated*, *AI-classified*, *inferred* or *hypothesis*, and a verification step flags anything the data cannot support.

> Observed competitor activity is a competitive signal, not a measure of performance. AdRadar never estimates spend, impressions, CTR, CPI or ROAS for competitors.

**MVP scope:** one EU market (DE or FR), 3 competitors, about 15 unique creatives each, one observation window. Two modes: **New ads** and **Competitor comparison**.

---

## Pipeline

```
Competitors + country + date range
        │
 1 Collect ............ collector/ad_library_bot.py (optional, Playwright, runs on your machine)
        │               → data/raw/<run>/ads.csv + frames/<library_id>_<t>s.png
        │               or: CSV / research-sheet import, or collect_ads.py (Meta API, metadata only)
 2 Metadata ........... processing/ingest.py: aliasing, validation, research-sheet mapping
        │
 3 Dedupe ............. processing/clean.py: exact duplicates, near-identical copy, and
        │               same video = one creative (perceptual hash of the frames); variant_count kept
 4 Format routing ..... analysis/media.py: video (timestamped screenshots or a video file),
        │               static image, carousel, text only
 5 Multimodal agent ... analysis/classify.py: Gemini or Claude sees the frames ("frame at 0.5s") + copy
        │
 6 Classification ..... analysis/taxonomy.py: schema built from config/taxonomies/*.yaml
        │               analysis/human_labels.py: hand-checked labels override → human_verified
 7 Quant analysis ..... metrics/tables.py: counts and shares with n, per unique creative
        │
 8 Growth insights .... insights/growth.py: findings + 5-8 ICE experiments (you set Impact/Ease)
        │
 9 Verification ....... insights/verify.py: cited IDs exist, numbers match metrics,
        │               banned claims, plus one LLM overclaim review
10 Report ............. report/: HTML (10 sections, Plotly, evidence frames) + CSV/JSON
```

Every creative carries an `evidence_source`: `observed`, `model_from_frames`, `model_from_text`, `rule_based` or `human_verified`.

## Quick start

```bash
pip install -r requirements.txt
export GEMINI_API_KEY=...             # Google AI Studio key: Gemini is the default model
# export ANTHROPIC_API_KEY=...        # optional: Claude instead (--provider claude, or the app's Model picker)
# with neither key the offline rule-based classifier runs
```

> **Gemini free tier:** about 20 requests per day per model, and a full MVP run needs ~48. AdRadar is built to spread one run over a few days without billing; see [Running on the free tier](#running-on-the-free-tier).

```bash
# UI
streamlit run app/streamlit_app.py

# Demo (synthetic data, fictional advertisers)
python run_analysis.py data/demo_synthetic_ads.csv --start 2026-11-01 --end 2026-11-30 \
  --industry "mobile puzzle games" --taxonomy mobile_puzzle_games --out outputs/demo_synthetic

pytest -q
```

## Collecting real ads (on your own machine)

Two steps, run from the repository folder: **collect** with the screenshot bot, then **analyse** with `run_analysis.py`.

> `collect_ads.py` is a different, optional tool: it pulls metadata only from the official Meta API (needs `META_ACCESS_TOKEN`) and takes no screenshots. For the MVP, use the bot below.

**1. One-time setup**

```bash
pip install -r requirements.txt
pip install playwright && playwright install chromium
export GEMINI_API_KEY=...        # Windows PowerShell: $env:GEMINI_API_KEY="..."
```

**2. Collect all three competitors into one dataset**

```bash
python -m adradar.collector.ad_library_bot \
    --advertiser "Royal Match" "Toon Blast" "Match Factory!" \
    --country DE --start 2026-11-01 --end 2026-11-30 --max 15 --headed
```

* Everything lands in one folder, `data/raw/202611_de/` by default: `ads.csv` (all advertisers), `frames/`, `state.json`, `run.json`.
* Advertiser names must match the page name in the Ad Library exactly. If a name search finds the wrong page, pass page ids in the same order: `--page-id 111 222 -` (`-` = search by name).
* If it stops (crash, closed laptop, Meta hiccup), run **the same command again**: finished ads are skipped and ads already saved count toward `--max`. To add a fourth advertiser later, run it with `--run-id 202611_de`.
* `--headed` shows the browser so you can accept the cookie banner on the first run.
* Video ads: paused and screenshotted at 0, 0.5, 1, 1.5, 2 and 3 s, plus 3 later frames for videos over 4 s → `frames/<library_id>_<t>s.png`. Image ads → `<library_id>_image.png`; carousels → `<library_id>_card<k>.png`. No video files are downloaded, and audio is not captured.
* Settings are in `config/collector.yaml` (screenshot times, delays, limits). Cards are found by the visible "Library ID" text; if Meta's layout breaks that, set `card_selector`.

**Already collected with a version from before 8 Dec 2026?** Those versions misread inactive ads (their run dates, shown as "13 Oct 2026 - 25 Nov 2026", ended up in the copy, so the ads had no launch date and were filtered out) and dropped copy lines that contain emoji. Fix an existing run in two steps:

```bash
# quick, offline: recover what the saved fields still contain
python -m adradar.collector.repair data/raw/<run>/ads.csv
# complete: re-read every card's details; existing screenshots are reused, so no new screenshots are taken
python -m adradar.collector.ad_library_bot --advertiser "Royal Match" "Toon Blast" "Match Factory!" \
    --country DE --start 2026-11-01 --end 2026-11-30 --max 15 --headed --run-id <run> --refresh
```

New runs save each card's raw text in a `card_text` column, so details can be re-parsed later without revisiting the site.

**3. Check, then analyse**

```bash
# selection funnel (how many ads each filter drops and why) + Gemini requests / free-tier days (uses no quota)
python run_analysis.py data/raw/202611_de/ads.csv --media-dir data/raw/202611_de/frames \
  --start 2026-11-01 --end 2026-11-30 --market DE --industry "mobile puzzle games" \
  --taxonomy mobile_puzzle_games --out outputs/de_2026_11 --plan

# the real run: same command without --plan; repeat it daily until it no longer says PARTIAL RUN
python run_analysis.py data/raw/202611_de/ads.csv --media-dir data/raw/202611_de/frames \
  --start 2026-11-01 --end 2026-11-30 --market DE --industry "mobile puzzle games" \
  --taxonomy mobile_puzzle_games --out outputs/de_2026_11
```

The report is `outputs/de_2026_11/report.html`. Once you have hand-labelled ~10 creatives (`eval/manual_labels_template.csv` → `eval/labels.csv`), add `--labels eval/labels.csv` to make them human-verified, and run `eval/evaluate.py` for the agreement numbers.

**Terms of use.** Meta's terms restrict automated collection. The collector is an optional module, kept deliberately low-volume (15 ads per advertiser, several seconds between actions), meant to be run rarely for research, and the report states this in its limitations. Commit frames and metadata to the repository, never raw video files.

## Running on the free tier

Every model answer is saved to `data/cache/llm/` (one small JSON file per request, keyed by a hash of the model, prompt, copy and screenshots). Running the same command again reuses saved answers instead of calling the model, so a run can be split across days:

```bash
# 1. how much is left?
python run_analysis.py data/raw/<run>/ads.csv --media-dir data/raw/<run>/frames <same options> --plan
#   Unique creatives: 45   Already classified (cached): 0   Still to classify: 45
#   Model requests needed: up to 48   Days at ~20 requests/day: 3

# 2. run it; it classifies until the daily quota runs out, then stops cleanly (exit code 3)
python run_analysis.py data/raw/<run>/ads.csv --media-dir data/raw/<run>/frames <same options>

# 3. the next day, run the exact same command again; repeat until it finishes without "PARTIAL RUN"
```

* A partial run still writes a report, marked **PARTIAL RUN** at the top of the limitations, with rule-based placeholder insights. The Gemini insights, experiments and overclaim review (3 requests) only run once every creative is classified.
* Quotas reset daily (around midnight Pacific time for Google AI Studio).
* Keep the options identical between days. Changing the model, taxonomy, prompts or screenshots changes the request, so those creatives are classified again.
* The cache holds model outputs only, never keys. Committing it makes the portfolio run reproducible without any API calls. Delete the folder (or set `ADRADAR_NO_CACHE=1`) to force fresh answers; `ADRADAR_CACHE_DIR` moves it.
* In the app, press **Run analysis** again the next day; a banner shows how many creatives are still waiting.
* `eval/evaluate.py --repeat 2` reuses the cache for the first pass only; the repeat is a fresh call so run-to-run consistency is real. Budget those requests too.

## Modes

| Mode | Creatives included |
|---|---|
| New ads | Launch date inside the window |
| Competitor comparison | Ran at some point inside the window: launched in it, or launched earlier and ended inside or after it (inactive cards show the run as "13 Oct 2026 - 25 Nov 2026"), or still active when observed. Ads with no end date and no in-window observation are reported as *unverifiable* |

One window is one snapshot: the report describes patterns, never trends. Period comparison and trend detection are future work (`metrics/trends.py` is kept for that).

## Human review

* **Labels:** pass `--labels` (CSV or JSON: `ad_id` plus taxonomy columns such as `hook_category`) or upload in the app. Those creatives become `human_verified`; the model's original labels stay in `model_labels` for evaluation.
* **Impact and Ease:** the experiment backlog starts with draft scores. In the app, edit them in the Experiments tab and re-rank. On the CLI, edit `ice_impact` / `ice_ease` in `experiment_backlog.csv` and re-run with `--ice-overrides <file>`. Confidence stays tied to the number of supporting creatives.

## Evaluation

```bash
python eval/evaluate.py data/raw/<run>/ads.csv eval/labels.csv --taxonomy mobile_puzzle_games \
    --media-dir data/raw/<run>/frames --llm
```

Reports per-field accuracy and Cohen's kappa against your ~10 hand-labelled ads, human first-tag vs blind re-tag agreement (the ceiling), run-to-run consistency, and dedupe precision/recall.

## Data

* `data/template_ads.csv`, `data/template_research_sheet.csv`: import templates. Leave fields blank when you did not observe them.
* `data/demo_synthetic_ads.csv`: invented ads from fictional advertisers (`is_synthetic=true`), for tests and demos only. Reports built from it carry a red warning banner.
* No real ads are bundled.

## Taxonomy

`config/taxonomies/default.yaml` is industry-agnostic; industry packs extend it (`mobile_puzzle_games`, `ecommerce_fashion_beauty`). A new industry needs a YAML file, not code. The LLM output schema is generated from the taxonomy, so the model cannot invent a category.

## Integrity rules (enforced in code)

* Missing values stay missing (`None` / `unknown`), never zero. Unknown labels are excluded from share denominators and reported as label coverage.
* Metrics count unique creatives; re-used videos count once (`variant_count` shows reuse).
* Visual labels are forced to `unknown` without frames or observation notes; a video hook read only from copy is prefixed `(copy)`.
* "Newly observed in this sample" is never reported as "new to the market"; one snapshot never supports a trend claim.
* Experiments are always `hypothesis`; ICE confidence is capped by the number of supporting creatives.
* All numbers come from `metrics/`. The LLM is told to copy them, and `verify.py` checks every percentage it writes.

## Configuration

| Env var | Default | |
|---|---|---|
| `GEMINI_API_KEY` | – | Enables Gemini (Google AI Studio) for classification, insights and the overclaim review |
| `ANTHROPIC_API_KEY` | – | Enables Claude as the alternative model |
| `ADRADAR_PROVIDER` | `gemini` if its key is set, else `claude` | Same as `--provider` on the CLI or the app's Model picker |
| `ADRADAR_GEMINI_MODEL` | `gemini-3.5-flash` | Gemini model for all LLM steps |
| `ADRADAR_CLAUDE_MODEL` | `claude-opus-5-5` | Claude model for all LLM steps |
| `ADRADAR_EFFORT` | `medium` | Thinking level for Gemini, effort for Claude; `low` is usually enough for classification |
| `ADRADAR_DISABLE_LLM` | – | Force the offline path |
| `META_ACCESS_TOKEN` | – | Only for `collect_ads.py` (Meta API metadata) |

## Project layout

```
adradar/collector/   ad_library_bot.py (Playwright screenshots), meta_ad_library.py (Graph API)
adradar/processing/  ingest.py (import + validation), clean.py (dedupe, windows, representatives)
adradar/analysis/    media.py (routing, frames), classify.py, taxonomy.py, human_labels.py, prompts/
adradar/metrics/     tables.py (snapshot metrics), trends.py (future: period comparison)
adradar/insights/    growth.py (findings, experiments), verify.py (checks + overclaim review)
adradar/report/      render.py, charts.py, templates/
adradar/pipeline.py  orchestration, exports, ICE overrides
app/                 Streamlit UI
config/              taxonomies/*.yaml, collector.yaml
data/                templates, synthetic demo; data/raw/ for collector runs
eval/                evaluation harness and label templates
docs/                architecture, collection protocol, case study outline
tests/               pytest suite (no network or API calls; collector tested on a local mock page)
run_analysis.py      CLI
```

## Limitations

* Ad libraries show visibility, not delivery or results.
* Video is analysed from still frames, not motion; audio (voiceover, music) is not captured.
* The collector depends on the Ad Library page layout and has only been tested against a local mock page; expect to adjust `config/collector.yaml` on the first real run.
* The rule-based classifier is a text-only baseline; use Gemini or Claude and check it against your hand labels before trusting a taxonomy.

## Roadmap

* **v2:** send Gemini the full video with audio (voiceover, music, pacing) instead of screenshots, when video files are available; period comparison and trends across repeated snapshots; more markets.
* Later: scheduled monitoring, creative similarity embeddings, TikTok Creative Center and Google Ads Transparency connectors, landing-page analysis.
