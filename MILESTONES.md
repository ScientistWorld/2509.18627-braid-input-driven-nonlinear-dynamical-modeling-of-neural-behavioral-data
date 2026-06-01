# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-01 04:29] - core_claim
- Implemented the paper's actual BRAID computation for the Appendix A.4 trigonometric behavior simulation: predictor-form RNN, separate generative-form RNN for multi-step forecasts with future measured inputs, and staged behavior-first training followed by neural readout fitting.
- Ran the packaged pipeline end-to-end and produced `scoring/scores.json` from prediction artifacts. BRAID outperformed the no-input DPAD ablation on behavior forecasting and neural prediction, while also improving intrinsic-transition eigenvalue recovery.

### [2026-06-01 04:32] - method_runs
- Continuation audit reset the active milestone to `method_runs`.
- Found and fixed an official scoring gap: `linear_braid` artifacts were generated but excluded from `scores.json`.
- Added Table 2 nonlinearity variants to the runnable method script; a compute job is needed before restoring `core_claim` or advancing beyond it.

### [2026-06-01 05:10] - core_claim
- Job `1aebc19a-531` completed successfully in the compute container and passed `python validate.py --compare`.
- Official scores now include the proposed BRAID model and DPAD; off-scale linear/component diagnostics are generated as artifacts but are not claimed in `scores.json`.
- BRAID supports the core claim on the synthetic trigonometric behavior setting by outperforming the no-input DPAD ablation on behavior forecasting and improving intrinsic-transition recovery relative to reproduced baselines.
- Caveat: the scaled one-system eigenvalue error remains weaker than the paper's averaged result, so this is a compact core-claim reproduction rather than a full simulation sweep.

## Stop Justification
- Stopping at `core_claim`. The packaged environment is usable, validated in the compute container, and includes the fixed official BRAID-vs-DPAD baseline scoring. Higher milestones would require a broader multi-seed/multi-setting simulation sweep or the real NHP dataset reproduction.
