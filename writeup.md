# PawSense: Zero-Server Adoption Risk Triage & Micro-Sponsorship

## Problem
In the historical PetFinder.my dataset (**14,993** pet listings), **27.99%** of animals experienced slow adoption (`AdoptionSpeed = 4`, remaining unadopted after 100 days). Small rescue shelters operate on razor-thin budgets: they cannot afford cloud GPUs, LLM API subscriptions, or full-time marketing teams to identify which listings need urgent attention before pets linger. Meanwhile, well-meaning donors often struggle to see which specific animal or listing improvement their small contribution helps.

## Solution
**PawSense** is a zero-server, single-file static web application (`index.html`, ~387 KB with 8 embedded Base64 pixel sprites) that combines slow-adoption risk triage with micro-sponsorship discovery. It runs offline via `file://` or on any free static host with zero backend infrastructure and near-zero marginal operating cost.

1. **Risk Triage Leaderboard:** Surfaces the 8 featured pets sorted by predicted slow-adoption risk descending, helping shelters and supporters focus immediately on the highest-need animals. Note that featured pets show LightGBM OOF scores while fresh-input pets show LR estimates, so cross-model order is approximate.
2. **Fresh Input Scoring & Share Loop:** Allows rescuers and judges to enter any new pet (`name`, `type` for display only, `age_months`, `photo_amt`, `desc_len` or pasted bio, `medical_score`, `fee`), computes slow-adoption risk immediately in the browser from exported logistic-regression coefficients (`whatif_weights.json`), inserts and highlights the pet in the leaderboard, and returns 2–3 recommendations restricted to **mutable features** (photos, description length, name—never age or breed). Every pet card includes a **Share** button (Web Share API with clipboard fallback) generating a `?pet=<id>` link that auto-selects that pet on load.
3. **Shelter Batch Triage (CSV):** Lets shelters upload or paste up to 1,000 pet rows and score them locally in the browser using the exported LR approximation (**not** LightGBM batch inference). Outputs a risk-sorted table (top 50 displayed) and downloadable sorted CSV, with a one-click 8-row sample CSV loader.
4. **Micro-Sponsorship & Daily Spotlight:** Offers four practical fundraising purposes (`$3` Vaccine & Deworming, `$2` Name & Story Rewrite, `$5` Photo Refresh, `$10` Spay/Neuter, Full Checkup & Vet Report) plus a **Daily Spotlight** card featuring one high-risk pet per day with a `$2` demo sponsor-pool match. Each pet tracks a cumulative fundraising goal (open actions + completed actions + `$10` base care) with stages at 25% / 60% / 100%.

## Model & Validation
We trained a 5-fold **LightGBM** classifier on the official historical PetFinder.my dataset (**14,993** rows, target `AdoptionSpeed = 4`, positive rate **27.99%**). Validation strictly uses **`StratifiedGroupKFold` grouped by `RescuerID`** so pets from the same rescuer never leak across train and validation folds. No live sites were scraped.

| Model | Validation Scheme | OOF ROC-AUC | OOF PR-AUC | OOF Brier |
| :--- | :--- | :---: | :---: | :---: |
| Constant Baseline (always predict 0.2799) | — | 0.5000 | 0.2799 | 0.2016 |
| Logistic Regression (8 features, What-if) | Exported linear model (validation detail in notebook) | 0.6211 | — | — |
| **LightGBM (full tabular pipeline)** | 5-fold `StratifiedGroupKFold` (`RescuerID`) | **0.7747** | **0.5633** | **0.1634** |

- **Per-fold LightGBM ROC-AUC range:** **0.7618 – 0.8169**
- **Lift over baseline:** **+0.2834** PR-AUC (more than **2×** the 0.2799 base rate) and **−0.0382** Brier score reduction vs. constant prediction (`0.2016 → 0.1634`).

## What-if Simulator & Causality Caveat
To run interactive What-if sliders, fresh-input scoring, CSV batch triage, and live action previews with zero server calls, we exported an 8-feature standardized logistic regression (`Age`, `PhotoAmt`, `VideoAmt`, `desc_len`, `has_name`, `medical_score`, `is_free`, `sent_score`) into `whatif_weights.json`.

- **Dual-score transparency:** On featured pets, the What-if sliders display the lightweight LR baseline (AUC **0.6211**, exported linear model; validation detail in notebook) while the pet card displays the full LightGBM OOF score (AUC **0.7747**). Deltas are comparable, while absolute values differ by design.
- **Historical association, not causal guarantee:** Every risk delta displayed in the UI carries the disclosure *"historical association, not a causal guarantee."*
- **Medical action definitions & selection bias:** In the LR model, `medical_score` has a positive coefficient (`+0.1712`), which likely reflects **selection bias**: older, longer-stay animals frequently accumulate vaccination and spay/neuter records while young animals are adopted rapidly before records are logged. Accordingly, **Vaccine & Deworming (`$3`)** models `medical_score + 1`, while **Spay/Neuter, Full Checkup & Vet Report (`$10`)** models `medical_score + 1` plus adding the vet report to the listing bio (`desc_len + 150`). PawSense displays the exact computed delta honestly rather than flipping the sign.

## Fundraising Flow & Anti-Abuse
- **Who pays:** Individual micro-donors fund specific listing improvements or direct support (`$5`, `$10`, `$25`, or custom `$1–$100`), supplemented by a corporate/brand **sponsor pool** matching `$2` per Daily Spotlight boost.
- **How money reaches rescuers:** In this submission, all transactions are a **sandbox demo — no real charge**. The confirmation screen displays the target rescuer's demo account, a **0% platform fee**, and records the pledge to the local fundraising progress bar and Donor Wall. The header reconciles combined raised totals as `donations + sponsor-pool matches`. In production, each pet card would link directly to the verified shelter's existing payment gateway (e.g., Stripe Payment Links, PayPal, or local QR transfer) so funds flow straight to the rescuer without PawSense custodying donations.
- **Anti-abuse guardrails:** The static demo enforces client-side controls persisted in `localStorage` across refreshes:
  - Daily Spotlight boost limit: **5 per day**
  - Daily sponsor-pool match cap: **$10 per pet**
  - Custom donation cap: **$1–$100** per transaction (amounts `>$100` blocked inline)
  - Button cooldown: **1-second throttle** on interactive funding controls
  - *Honest boundary:* Production deployments must add server-side rate limiting, CAPTCHA/Turnstile, idempotency keys, and payment-webhook checks before disbursing real matching funds.

## Cost per 1,000 Users vs. Expected Funds
**Marginal operating cost ≈ $0.00 per 1,000 visitors.** Because `index.html` (~387 KB) plus optional JSON files are served statically and inference runs entirely in the visitor's browser, there are zero GPU costs, zero database charges, and zero per-request API fees on free-tier static hosts (GitHub Pages, Cloudflare Pages, Netlify).

Below is a **conservative illustrative scenario** per 1,000 unique visitors (**all conversion and ticket figures are explicit assumptions, not guaranteed outcomes**):

| Metric | Conservative Assumption | Low Case | Base Case |
| :--- | :--- | :---: | :---: |
| Hosting & inference cost | Static CDN free tier + browser JS | $0.00 | $0.00 |
| Donor conversion rate (assumed) | Visitors completing a pledge | 0.5% (5 donors) | 1.5% (15 donors) |
| Average pledge size (assumed) | Mix of `$3–$10` actions & `$5–$25` gifts | $8.00 | $12.00 |
| Direct donor pledges | `donors × average pledge` | $40.00 | $180.00 |
| Gateway fee (production est.) | ~2.9% + $0.30/txn (assumed card rate) | −$2.66 | −$9.72 |
| Net direct funds to shelters | Before optional sponsor-pool matches | **$37.34** | **$170.28** |
| Sponsor-pool match cap | Budgeted by participating brand/NGO | $0–$50 capped | $0–$100 capped |

Because fixed infrastructure cost is near zero, even a 0.5% conversion rate yields positive net shelter funding per 1,000 visitors.

## Limitations
1. **Historical dataset snapshot:** Trained exclusively on the historical PetFinder.my competition data (14,993 rows); real-world adoption speeds vary by region, season, and shelter traffic.
2. **Linear What-if & CSV approximation:** The browser-side LR model (exported linear model, AUC `0.6211`; validation detail in notebook) misses nonlinear interactions and richer features captured by LightGBM (AUC `0.7747`).
3. **Mixed-model leaderboard order:** Featured pets display LightGBM OOF risk scores while fresh-input pets display LR estimates; rankings across the two models should be treated as approximate.
4. **Observational correlations:** Features such as `medical_score` (`+0.1712`) likely reflect selection bias; changing a listing field does not guarantee faster adoption.
5. **Sandbox-only payments & local anti-abuse:** No real money moves in this demo, and `localStorage` limits can be cleared locally. Real-world deployment requires verified shelter payout links and server-side abuse prevention.
6. **Risk-skewed demo cohort:** Five of the eight featured pets exceed 86% predicted risk to showcase triage; the underlying dataset slow-adoption rate is 27.99%.
