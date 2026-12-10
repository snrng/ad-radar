# Architecture

```
Competitors + country + window (AnalysisConfig)
   │
   ▼
1 Collect ─ collector/ad_library_bot.py (Playwright, optional, on your machine)
   │          ads.csv + frames/<id>_<t>s.png ; or CSV / research-sheet import
   ▼
2 Metadata ─ processing/ingest.py (aliases, validation, manual_labels kept apart)
   ▼
3 Dedupe ─ processing/clean.py: exact dups → near-identical copy → same video
   │        (dHash of frames matched by timestamp) → one representative per creative
   ▼
4 Format routing ─ analysis/media.py: video | static_image | carousel | text_only
   ▼
5 Multimodal agent ─ analysis/classify.py: Gemini (default) or Claude, structured output on frames + copy
   ▼
6 Classification ─ taxonomy Literal enums + enforce_integrity; human_labels → human_verified
   ▼
7 Quant analysis ─ metrics/tables.py (per unique creative, every share with its n)
   ▼
8 Growth insights ─ insights/growth.py (findings, 5-8 ICE experiments, human Impact/Ease)
   ▼
9 Verification ─ insights/verify.py: regex + number checks, then one LLM overclaim review
   ▼
10 Report ─ report/render.py: HTML with evidence frames, CSV / JSON exports
```

## Design choices

* **Screenshots, not video files.** The collector seeks the paused video element and screenshots it at 0, 0.5, 1, 1.5, 2, 3 s plus 3 later frames. The hook window is dense because that is where creative decisions live. Audio is out of scope for v1 (sending Gemini the full video with audio is the v2 option).
* **The unit of analysis is the unique creative.** Advertisers run one video under many ad IDs; counting ads would let one video dominate every share. Reuse is reported separately as `variant_count`.
* **One LLM interface, two providers.** `llm.structured_call` takes neutral text/image blocks and a Pydantic output model; `gemini` (google-genai, JSON schema output) and `claude` (Anthropic structured outputs) each translate and validate. Changing model is a setting, not a code change.
* **Agents are plain functions with typed inputs and outputs.** Each LLM step is one structured-output call returning a Pydantic object, and each has a deterministic fallback with the same schema, so the app runs offline and tests need no key.
* **Numbers never come from the LLM.** It receives calculated tables; `verify.py` checks every percentage it writes (±1 pp) and every ad ID it cites. The overclaim review only adds warnings, it never edits text.
* **Provenance is a field.** `Finding.provenance`, `CreativeAnalysis.evidence_source`, `Experiment.impact_set_by`; the report renders them as badges and columns.
* **Taxonomies and collector selectors are config**, not code (`config/`).
* **Storage is files.** `AdRecord` maps 1:1 to a table if a database is ever needed.
