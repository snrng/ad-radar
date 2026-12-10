# Portfolio case study outline (fill after the real-data run)

1. **Problem** – UA teams spend hours each week scrolling ad libraries; the output is screenshots and opinions, not structured evidence.
2. **What I built** – AdRadar pipeline (link architecture diagram). One paragraph on the integrity rules: observed vs calculated vs AI-classified vs inferred vs hypothesis.
3. **Data** – ~45 unique creatives from 3 puzzle-game advertisers in one EU market, one window; collected with the screenshot bot (or by hand). State coverage honestly: frames analysed vs copy-only, audio not captured, reuse (ads per creative).
4. **Findings** – 3 to 4 findings from the report, each with its evidence (ad ids, shares). Only claims that passed verification.
5. **Experiments** – top 3 from the ICE backlog with hypothesis, control/treatment, KPI and guardrail.
6. **Quality** – evaluation table on ~10 hand-labelled creatives: the model vs my labels per attribute (accuracy, kappa), my own blind re-tag agreement as the ceiling, dedupe precision/recall, verification and overclaim flags caught and fixed.
7. **What I would do next** – Gemini on full video with audio (v2), repeated snapshots for trend detection, more markets.
8. **Skills shown** – competitive intelligence, creative strategy, experiment design, analytics, AI workflow design.
