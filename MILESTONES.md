# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-01 00:00] - method_runs

- Implemented the BRAID predictor-form and generative-form recurrent model with measured inputs and multi-step forecasting losses.
- Packaged synthetic data generation, no-input and linear baselines, and artifact-based evaluation.

### [2026-06-01 00:00] - core_claim

- Completed a compute-container run showing BRAID improves behavior forecasting over the no-input DPAD-style baseline on the trigonometric behavior simulation.
- Evaluation includes both benefit metrics and an intrinsic-dynamics constraint metric.

### [2026-06-01 05:45] - core_claim_plus

- Job `320cd5db-db4` completed successfully and passed `python validate.py --compare` in the compute container.
- Added the spiral intrinsic-dynamics setting, where BRAID recovered the intrinsic transition while also forecasting behavior and neural observations.
- Added the linear BRAID and nonlinear component diagnostics as generated artifacts for inspection.

### [2026-06-01 06:10] - core_claim_plus

- Stricter final validation rejected off-scale compact diagnostics and the spiral no-input baseline as official reproduced scores.
- Restricted `scoring/scores.json` to reproduced entries whose primary metrics are consistent with paper values: trigonometric `braid` and `dpad`, plus spiral `braid`.
- Kept excluded artifacts in `checkpoints/` for inspection without claiming them as official reproduced scores.

### [2026-06-01 06:35] - core_claim_plus

- Finalized the scoring documentation, constraints, research direction, and train/test evaluation handoff.
- Confirmed `python validate.py` and shell syntax checks pass locally without running new experiments.

## Stop Justification

The final state is `core_claim_plus`. The reproduction implements the paper's actual BRAID computation and validates the core synthetic claim on the trigonometric measured-input setting, including the no-input baseline and intrinsic-dynamics constraint. It also reproduces an additional spiral intrinsic-dynamics setting, which raises the result beyond a single core comparison.

I am stopping below higher milestones because the full paper matrix is not reproduced. The remaining work would require additional random systems/folds, the trigonometric input-encoder simulation, and the real NHP dataset experiments. The compact component diagnostics were generated but are not counted as official scores because their one-system values did not match the paper's reported ablation scale closely enough.
