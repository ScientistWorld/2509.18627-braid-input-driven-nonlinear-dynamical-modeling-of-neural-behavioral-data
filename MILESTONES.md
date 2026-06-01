# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-01 04:15] - none
- Read the BRAID paper and identified the core reproducible claim.
- Implemented a scaled synthetic BRAID pipeline; no compute job has completed yet, so no higher milestone is claimed.

### [2026-06-01 04:22] - core_claim
- Completed job `cda9eddc-19e`, running linear BRAID, no-input DPAD, and BRAID on the synthetic trigonometric-behavior system.
- BRAID achieved higher behavior CC, higher neural CC, and lower eigenvalue error than both implemented baselines in `scoring/scores.json`.
- The environment now demonstrates the central claim on a scaled synthetic setting: modeling inputs and nonlinear behavior while learning a separate generative transition improves forecasting and intrinsic-dynamics recovery.

## Stop Justification
