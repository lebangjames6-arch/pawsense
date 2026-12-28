# PawSense

**AI triage for slow-adoption pets + micro-sponsorship, zero server cost.**

PawSense helps resource-constrained animal shelters identify pets at high risk of slow adoption (`AdoptionSpeed = 4`) and convert listing improvements into transparent micro-sponsorship actions—all inside a single static HTML file with browser-local inference.

- **Live Demo:** https://lebangjames6-arch.github.io/pawsense/
- **Kaggle Notebook:** https://www.kaggle.com/code/lebangjames6/pawsense-baseline-v1-lgbm-json-export
- **Demo Video (≤3 min):** `[Demo Video URL Placeholder]`

---

## Features

- **Risk Triage Leaderboard:** Ranks the 8 featured pets (with embedded Base64 pixel sprites) by slow-adoption risk descending. Featured pets use LightGBM OOF scores; fresh-input pets use LR estimates (mixed-model order is approximate). Demo set is risk-skewed (5 of 8 featured pets >86% predicted risk) to showcase triage.
- **Fresh Input Scoring (Judge-Ready):** Add any new pet (`name`, `type` for display only, `age_months`, `photo_amt`, `desc_len` or pasted listing text, `medical_score`, `fee`). Computes risk locally using `whatif_weights.json`, inserts and highlights it in the leaderboard, and returns 2–3 recommendations for **mutable features only** (photos, description length, name—never age or breed).
- **Shelter Batch Triage (CSV):** Upload or paste up to 1,000 rows (`name,type,age_months,photo_amt,desc_len,medical_score,fee`) for browser-local **LR approximation** scoring (**not** LightGBM batch inference). Missing columns fall back to dataset means with a notice. Includes a one-click 8-row sample CSV loader, top-50 sorted table view, and sorted CSV download.
- **Share Loop (`?pet=<id>`):** Each pet card includes a **Share** button (Web Share API with clipboard fallback) containing the pet's name, risk score, and a deep link (`?pet=<id>`) that auto-selects that pet on load.
- **Synced What-if Simulator:** Sliders for photo count, description length, and dedicated name initialize to the currently selected pet's real values while holding other features constant (missing fields fall back to dataset means). Explicitly displays both the LR baseline and the LightGBM card score for comparison.
- **Model-Computed Micro-Sponsorship Actions:** Four fundraising purposes (`$3` Vaccine & Deworming: `medical_score + 1`; `$2` Name & Story Rewrite: `has_name 0→1` & `desc_len + 200`; `$5` Photo Refresh: `PhotoAmt + 3`; `$10` Spay/Neuter, Full Checkup & Vet Report: `medical_score + 1` & `desc_len + 150`) calculate risk deltas live from LR coefficients and clearly disclose historical association and medical selection bias.
- **Dynamic Cumulative Fundraising Goal & Stages:** Each pet's goal equals `remaining actions + completed actions + $10 base care` (so progress never regresses when an action is funded). Evolution stages advance by goal percentage (`25% / 60% / 100%`).
- **Daily Spotlight:** Features one high-risk pet per day. Clicking **Boost spotlight** triggers a `$2` match from a **demo sponsor pool** (sandbox). Header total reconciles `donations + sponsor-pool matches`.
- **Sandbox Payment Loop & Donor Wall:** Preset (`$5`/`$10`/`$25`) or custom (`$1–$100`) sponsorship flows through a confirmation modal (rescuer demo account, `0%` platform fee, *"Sandbox demo — no real charge"*) into a success state, updating the pet's fundraising bar and the local donor wall. Sound starts **off** by default.
- **Offline Single-File Architecture:** All 8 pixel sprites and fallback data are embedded directly inside `index.html` (~387 KB). On load, it attempts to fetch `./pawsense_pets.json` and `./whatif_weights.json` and silently falls back to embedded copies when opened via `file://`.

---

## Model & Metrics

Trained on the official historical **PetFinder.my Adoption Prediction** dataset (**14,993** rows; target `AdoptionSpeed = 4`, positive rate **27.99%**). No live websites were scraped.

| Model | Validation Scheme | OOF ROC-AUC | OOF PR-AUC | OOF Brier |
| :--- | :--- | :---: | :---: | :---: |
| Constant baseline (predict 27.99%) | — | 0.5000 | 0.2799 | 0.2016 |
| Logistic Regression (8 features, What-if) | Exported linear model (validation detail in notebook) | 0.6211 | — | — |
| **LightGBM (full feature pipeline)** | 5-fold `StratifiedGroupKFold` by `RescuerID` | **0.7747** | **0.5633** | **0.1634** |

- **Fold AUC range (LightGBM):** `0.7618 – 0.8169`
- **Important note on causality:** All What-if sliders, CSV batch scores, and action deltas reflect **historical association, not a causal guarantee**.
- **Medical selection bias:** In the 8-feature LR model, `medical_score` has a positive coefficient (`+0.1712`), which **likely reflects** selection bias: older, longer-stay pets often accumulate vaccination and spay/neuter records before adoption, whereas young kittens and puppies are adopted before records are entered.

---

## Local Run & Hosting

1. **Instant offline run:** Double-click `index.html` in any modern browser. Zero install, zero server, zero internet required.
2. **Optional static server (to test JSON fetch):**
   ```bash
   python3 -m http.server 8000
   ```
   Open `http://localhost:8000/index.html`.
3. **Zero-cost deployment:** Upload `index.html`, `pawsense_pets.json`, `whatif_weights.json`, and `LICENSE` to GitHub Pages, Cloudflare Pages, Netlify Free, or a shelter's existing static host.

---

## Cost Breakdown (Per 1,000 Users)

| Component | Architecture | Est. Cost / 1,000 Users |
| :--- | :--- | :---: |
| Hosting (`index.html` + JSON, ~420 KB) | Static CDN (GitHub / Cloudflare Pages free tier) | $0.00 |
| Model Inference | Browser-local JavaScript (LR weights) | $0.00 |
| Database / Backend API | None (client-side `localStorage` for demo) | $0.00 |
| LLM / Paid External APIs | None | $0.00 |
| **Total Marginal Operating Cost** | **Zero-server static site** | **≈ $0.00** |

*Note: Production payment processing charges standard gateway fees (e.g., ~2.9% + $0.30/transaction for card payments) when connected to a real shelter payment link.*

---

## Anti-Abuse & Honest Boundaries

In this static demo, client-side guardrails persist in `localStorage` across page refreshes:
- **Spotlight limit:** 5 boosts per day.
- **Per-pet sponsor-pool match cap:** `$10` per day.
- **Custom donation cap:** `$1–$100` per transaction (amounts above `$100` are blocked client-side with an explanatory message).
- **Button cooldown:** 1-second click throttle on boost, action, and donation buttons.

**Honest boundary:** Client-side `localStorage` controls protect demo UX only. A production deployment must enforce server-side rate limiting, CAPTCHA / Cloudflare Turnstile, idempotency keys, and payment-webhook verification before disbursing real matching funds.

---

## Reproduction

1. **Open Notebook:** https://www.kaggle.com/code/lebangjames6/pawsense-baseline-v1-lgbm-json-export
2. **Mount Data:** Attach the official **PetFinder.my Adoption Prediction** competition dataset (14,993 training rows). No live shelter sites are scraped.
3. **Run Order:** Execute all cells top-to-bottom (feature engineering → 5-fold `StratifiedGroupKFold` LightGBM training → LR What-if fit & export → evaluation cells `(a)`–`(e)` from `notebook_cells.py`).
4. **Exported Artifacts:**
   - `whatif_weights.json` — scaler means, scales, LR coefficients, intercept, and verified metrics
   - `pawsense_pets.json` — 60 demo pets (risk-skewed sample) with precomputed LightGBM OOF risk probabilities
5. **Estimated Runtime:** `under review` (use Cell `(e)` profiling timers in `notebook_cells.py` to measure exact stage durations on your Kaggle environment).

---

## License

- **Code (`index.html`, `notebook_cells.py`):** [Apache License 2.0](./LICENSE)
- **Documentation (`README.md`, `writeup.md`):** CC BY 4.0
