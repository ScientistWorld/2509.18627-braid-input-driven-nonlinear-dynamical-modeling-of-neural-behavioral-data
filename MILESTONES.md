# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-06-01 04:29] - core_claim
- Implemented the paper's actual BRAID computation for the Appendix A.4 trigonometric behavior simulation: predictor-form RNN, separate generative-form RNN for multi-step forecasts with future measured inputs, and staged behavior-first training followed by neural readout fitting.
- Ran the packaged pipeline end-to-end and produced `scoring/scores.json` from prediction artifacts. BRAID outperformed the no-input DPAD ablation on behavior forecasting and neural prediction, while also improving intrinsic-transition eigenvalue recovery.

### [2026-06-01 04:32] - method_runs
- Continuation audit reset the active milestone to `method_runs`.
- Found and fixed an official scoring gap: `linear_braid` artifacts were generated but excluded from `scores.json`.
- Added Table 2 nonlinearity variants to the runnable method script; a compute job is needed before restoring `core_claim` or advancing beyond it.

## Stop Justification
- Not stopped. Current work is being resubmitted as a packaged reproducibility job.
