# WM-811K Wafer-Map Defect Classifier — Verified Resume Facts

- **Dataset & Leakage-Free Split:** Processed `811,457` raw wafer maps (`172,950` labelled across 9 classes, `10,762` unique lots) into a compact `64x64 uint8` cache [Cell 2]; split 70/15/15 by `lotName` (`123,588` train / `24,590` val / `24,772` test) with zero lot overlap [Cell 4].
- **Feature-Engineered Baseline:** Built 30 radial, angular, Radon, and connected-component features [Cell 5]; class-weighted LightGBM achieved `0.8676` 9-class macro-F1 (`0.8533` defect-only) on natural val [Cell 6].
- **Compact CNN & Ablation:** Trained a `835,369`-parameter CNN (<1M params) across 3 losses x 3 seeds; `ce` won on val at `0.9006 ± 0.0009` macro-F1 [Cell 7], with dihedral (`rot90`/flip) augmentation adding `+0.0153` macro-F1 on val [Cell 8].
- **Held-Out Test Evaluation:** Evaluated once on `24,772` unseen-lot test wafers, achieving `0.8820` 9-class macro-F1 and `0.8686` 8-class defect-only macro-F1 [Cell 8].
- **Calibration & Abstention:** Val-fitted temperature scaling (`T=0.7786`) reduced test ECE from `0.0102` to `0.0045` [Cell 10]. Using `max_softmax` tuned on val for 95% defect precision achieved `0.9233` test defect precision at `0.8709` defect coverage (`0.0321` overall abstain rate) [Cell 11].
- **OOD & Synthetic Mixed-Map Stress Test:**
  - Omitting `Donut` (n=76 val): Max-Softmax AUROC = `0.8674`, Energy AUROC = `0.3504` [Cell 12]
  - Omitting `Scratch` (n=157 val): Max-Softmax AUROC = `0.8983`, Energy AUROC = `0.8990` [Cell 12]
  - SYNTHETIC mixed-defect maps (n=400, union of fail dies): `0.2700` abstain rate (max-softmax) [Cell 12].
- **Explainability & Serving:** Implemented hook-based Grad-CAM passing randomized-weights sanity check (mean MAD=`0.2782`, mean r=`0.1897`) [Cell 13]; packaged FastAPI `/predict` & `/health` service, CPU Dockerfile, `TestClient` suite, and PSI drift monitor (`PSI=0.2263`, `MODERATE_DRIFT (>=0.10)`) [Cell 15b].
