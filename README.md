# PawSense

Zero-server adoption risk triage and micro-sponsorship for resource-constrained shelters.

- `index.html` — single-file frontend, browser-local inference
- `whatif_weights.json` — 8 logistic-regression What-if weights
- `pawsense_pets.json` — 60 representative demo pets

Model: LightGBM, StratifiedGroupKFold by RescuerID, OOF AUC 0.7257.
Notebook: https://www.kaggle.com/code/lebangjames6/pawsense-baseline-v1-lgbm-json-export

License: Apache-2.0 (code), CC BY 4.0 (docs)
