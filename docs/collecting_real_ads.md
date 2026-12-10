# Collecting real ads for the case study

AdRadar ships with no real ad data. The MVP sample is **one EU market (DE or FR), 3 competitors, about 15 unique creatives each**.

## Option A: the collector (recommended)

Run `adradar/collector/ad_library_bot.py` on your own machine (see the README). It saves metadata and timestamped screenshots per ad to `data/raw/<run>/`. Use `--headed` on the first run so you can see what it does and accept the cookie prompt. Then hand-label about 10 of the collected creatives (`eval/manual_labels_template.csv`) before looking at the model's labels.

## Option B: manual collection

The protocol below takes roughly 60 to 90 minutes for 45 ads.

## Target sample

| Advertiser (Ad Library page) | Target ads |
|---|---|
| Royal Match | ~15 unique creatives |
| Toon Blast | ~15 |
| Match Factory! | ~15 |

Count unique creatives, not ad IDs: the same video often runs under several IDs. AdRadar groups those automatically.

## Settings

1. Open https://www.facebook.com/ads/library/
2. Country: pick one EU market and keep it fixed (Germany or France). Ad category: All ads.
3. Search the advertiser name and open the official page (check the verified badge and page name).
4. Filters: platform Facebook + Instagram (record which you used), date range = your analysis window.
5. Sort by newest if available. Take ads in the order shown; do not cherry-pick "interesting" ones, or the shares will be biased.

## Per ad, fill one row of `data/template_ads.csv`

| Column | Where it comes from |
|---|---|
| `ad_id` | "Library ID" on the ad card |
| `advertiser` | Page name exactly as shown |
| `ad_url` | `https://www.facebook.com/ads/library/?id=<Library ID>` |
| `launch_date` | "Started running on" |
| `end_date` | Only if the card shows an end date (inactive ads) |
| `status` | Active / Inactive label on the card |
| `observation_date`, `collected_at` | The day you collected it |
| `market`, `language` | Country filter you used; language of the copy |
| `ad_format`, `media_type` | single_image / video / carousel; image / video |
| `headline`, `ad_text`, `description`, `cta` | Copy exactly as shown. If the ad has several versions, use the first and note "multiple versions" in `visual_notes` |
| `media_refs` | File name of a screenshot you saved (optional, helps variant detection) |
| `visual_notes` | Only what you saw: style (gameplay capture, 3D animation, live action), characters, on-screen text |
| `first_3s_notes` | Only if you watched the video: what happens in the first 3 seconds |
| `transcript` | On-screen text or voiceover, if you captured it |
| `source` | `meta_ad_library_manual` |
| `is_synthetic` | `false` |

Leave a cell empty when you did not observe it. Empty is better than a guess: AdRadar treats empty as unknown and reports it as a coverage gap.

## Alternative: your own research sheet

`data/template_research_sheet.csv` (columns: Game, Studio, Genre, Library ID, Activity, Start date, End date, Date collected, Days running, Hook type, First 3 seconds, On-screen text, Gameplay shown, CTA, Length, Landing link, Re-tag, Notes, Ad copy "headline | body", Country, Format) imports directly. How it maps:

* Game → advertiser; Library ID → ad id and Ad Library link; Activity → status; Date collected → observation date.
* First 3 seconds → first-3-seconds notes; On-screen text → transcript; Gameplay shown and Notes → visual notes.
* Ad copy is split on the first `|` into headline and body.
* Length > 0 marks the ad as a video. Days running is ignored (recomputed).
* **Hook type and Re-tag are stored as your manual labels and are never shown to the classifier.** `python eval/evaluate.py data/real_ads.csv --taxonomy mobile_puzzle_games --llm` then reports the model vs your labels and your own day-1 vs day-2 consistency.
* Studio and Genre are kept as extra fields.

Screenshots make the analysis much better: the model reads them directly. Name them `<Library ID>_<seconds>s.png` (for example `123456_0.5s.png`) and list them in `media_refs`; with two or more timestamped screenshots the ad is analysed as a video.

## Labels for the evaluation (recommended)

For 15 to 20 of the ads, fill `eval/manual_labels_template.csv` with your own hook_category, creative_concept and emotional_appeal labels (values from `config/taxonomies/mobile_puzzle_games.yaml`) **before** running AdRadar. Then run:

```bash
python eval/evaluate.py data/real_ads.csv eval/manual_labels.csv --taxonomy mobile_puzzle_games --llm --repeat 2
```

This gives agreement (accuracy, Cohen's kappa) between the model and you, run-to-run consistency, and structured-output validity. These are the numbers to quote in the case study.

## Terms of service

Meta's terms restrict automated collection. The collector is optional, low-volume by default (15 ads per advertiser, pauses of several seconds), meant for occasional research runs, and the report says it was used. Do not raise the limits or run it on a schedule. The optional API connector (`adradar/collector/meta_ad_library.py`) needs a verified Meta developer account; for commercial (non-political) ads, Meta's API is documented as covering ads delivered in the EU / UK. Check Meta's current terms before using it.
