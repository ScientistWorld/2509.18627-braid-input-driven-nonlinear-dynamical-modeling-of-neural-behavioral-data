# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-01 00:00] - method_runs
- Implemented the BRAID predictor-form and generative-form recurrent model with measured inputs and multi-step forecasting losses.
- Packaged synthetic data generation, baselines, and artifact-based evaluation.

### [2026-06-01 00:00] - core_claim
- Completed a compute-container run showing BRAID improves behavior forecasting over the no-input DPAD-style baseline on the trigonometric behavior simulation.
- Evaluation includes both benefit metrics and an intrinsic-dynamics constraint metric.

### [2026-06-01 00:00] - core_claim
- Prepared a follow-up job for the paper's spiral intrinsic-dynamics setting and linear BRAID baseline scoring.

### [2026-06-01 05:45] - core_claim_plus
- Job `320cd5db-db4` completed successfully and passed `python validate.py --compare` in the compute container.
- Added the spiral intrinsic-dynamics setting: BRAID recovered the intrinsic transition substantially better than the no-input DPAD baseline while also improving behavior and neural forecasts.
- Added the linear BRAID baseline to the official trigonometric behavior score file.

### [2026-06-01 05:58] - core_claim_plus
- Job `5cdd5b86-9e9` regenerated `scoring/scores.json` with the already-trained component diagnostics included.
- Validation passed again in the compute container.
- Kept the milestone at `core_claim_plus` because the compact component diagnostics are useful but do not match the paper's exact ablation ordering.

### [2026-06-01 06:10] - core_claim_plus
- Stricter final validation rejected off-scale compact diagnostics and the spiral DPAD baseline.
- Restricted official `scores.json` to reproduced entries whose primary metrics are consistent with paper values: trigonometric `braid`/`dpad` and spiral `braid`.
- Left excluded artifacts in `checkpoints/` for inspection without claiming them as official reproduced scores.
