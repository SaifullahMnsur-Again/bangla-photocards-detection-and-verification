# Phase 4 — A4ii news fact-checking (web evidence + small language models)

Is the **news** in a photocard true? The card's look is phase 3; here only its claim is checked against the web.
There are no news-truth labels before the final stage of the project, so this phase produces **verdicts and
label-free measures**, not accuracy. `is_fake` labels the card (forged or not), not its news, and is only used to
describe the verdicts.

| Step | Call | Output |
|---|---|---|
| Claims | `p4.prepare(cfg)` | claim per card from the phase-2 OCR: cleaned headline, parsed date, QR link |
| Rewrite | `p4.rewrite(ctx)` | `slm` flow: one SLM fixes OCR spelling, states the claim, writes 2 queries + English translation |
| Evidence | `p4.retrieve(ctx)` | search → fetch → passages → ranking (multilingual-e5); evidence sets `all` / `no_factcheck`; QR check |
| Verdicts | `p4.run_models(ctx)` | every SLM × card × query flow × evidence set: supported / refuted / not enough evidence |
| Compare | `p4.compare(ctx)` | decision rate, stability under option order, sensitivity, kappa between models, speed |
| Final | `p4.finalize(ctx, model="preferred")` | chosen configuration, final verdicts, explanations, `final/gallery.html`, card images with verdicts (inline + `final/verdict_cards*.jpg`) |

**Search (no API keys):** `ddgs` web + news search, Google News RSS (date window around the card date), Google News
restricted to Bangladeshi outlet sites, web search on fact-checking sites (Rumor Scanner, FactWatch, Dismislab), the
page behind the card's QR code; optional GDELT. Pages are fetched and extracted with trafilatura.

**Models** (`config.yaml → models`, ≤ 3B): Qwen2.5-1.5B/3B, Qwen3-1.7B, Qwen3.5-2B, Gemma-4-E2B, Llama-3.2-3B (gated:
Kaggle secret `HF_TOKEN`), TituLM-3B (Bangla, base model); Qwen3-4B as a reference only. A model that cannot be loaded
is skipped and logged (`outputs/phase4_factcheck/models/<model>/error.json`).

**Verdict scoring:** the answer is read from the probabilities of the option letters (A/B/C) after "Answer: (",
averaged over rotated option orders — deterministic, always valid, and it gives the stability measure.

**Caching:** searches, pages, rewrites and verdict rows are cached; a re-run (or `resume_from` with the previous output)
adds only what is missing — e.g. first the test split, later `data.splits: [train, val, test]`.
