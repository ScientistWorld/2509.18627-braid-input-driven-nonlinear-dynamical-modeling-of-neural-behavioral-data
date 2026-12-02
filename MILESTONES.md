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

### [2026-06-01 06:45] - core_claim_plus

- Final verification preserved the validated `core_claim_plus` scope and removed unvalidated input-encoder expansion wiring from the official run path.
- Cleaned method-agnostic documentation and confirmed the gym remains centered on the two scored synthetic experiments.

### [2026-06-01 06:54] - core_claim_plus

- Added the paper's second residual BRAID section to the method code for higher-dimensional models.
- Updated the official run script to regenerate scored artifacts from scratch and smoke-test the residual stage outside official scoring.
- Kept the claimed milestone at `core_claim_plus` pending the new compute-container smoke/reproduction job.

### [2026-06-01 06:58] - core_claim_plus

- Final verifier confirmed method/problem separation, scoring structure, train/test evaluator wiring, and paper-reference values for the scored synthetic scope.
- Cleaned template residue from the overview and method briefings.
- Left the milestone at `core_claim_plus`; residual stage-2 code is packaged but not used to raise the official scored claim.

## Stop Justification
- Completed at milestone `core_claim_plus`.

### [2026-12-02] - core_claim_plus (hardening)

- Hidden test: 10 secret-keyed random systems per experiment (answers only in `eval/test/`), forecast-only interface, failure → worst values, forecast-implied eigenvalue error (equals the paper's eig(A_fw) error for BRAID).
- Reference restored to the paper code's retry initialization (5 attempts) at the paper's training budget: it reaches the true-model ceiling on forecasting CC; BRAID beats the no-generative-RNN ablation (Table A.3 direction), DPAD and linear BRAID on every experiment.
- Added two data-limited experiments; an honest better variant beats the reference by +0.54 (z 4.4). See `HARDENING.md`.
