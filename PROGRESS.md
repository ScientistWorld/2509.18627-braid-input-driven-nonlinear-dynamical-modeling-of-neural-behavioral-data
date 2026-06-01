# Progress

## What Works

Implemented a scaled synthetic BRAID reproduction for the paper's trigonometric behavior and spiral behavior-manifold simulations. The code includes the appendix synthetic data generation, BRAID predictor and generative RNNs, multi-step forecasting losses, staged behavior-first then neural-readout training, the linear/no-input baselines, and the nonlinear-component diagnostic variants reported in the paper's synthetic table.

## Results

Job `cda9eddc-19e` completed the first end-to-end reproduction on CPU. Continuation job `1aebc19a-531` reran the fixed package on GPU and passed `python validate.py --compare` inside the compute container. Expansion job `320cd5db-db4` added the paper's spiral intrinsic-dynamics simulation, the official linear BRAID baseline, and the trained component diagnostics, and also passed validation.

This supports `core_claim_plus` on two synthetic settings: the proposed input-driven nonlinear BRAID model beats no-input and linear baselines on the trigonometric behavior setting, and it beats the no-input baseline on the spiral intrinsic-dynamics setting.

On the synthetic trigonometric-behavior setting, the proposed BRAID variant outperformed the validated no-input DPAD baseline and the linear input-driven baseline:

- Behavior CC h1: BRAID 0.8975, linear BRAID 0.8579, DPAD 0.5677.
- Neural CC h1: BRAID 0.5488, linear BRAID 0.4550, DPAD 0.3815.
- log10 eigenvalue error: BRAID 0.1081, linear BRAID 0.2318, DPAD 0.3454, where lower is better.

On the spiral intrinsic-dynamics setting, BRAID reproduced the paper's qualitative result that input-driven modeling recovers the intrinsic transition far better than the no-input baseline:

- log10 eigenvalue error: BRAID -2.3592, DPAD -0.2435.
- Behavior CC h1: BRAID 0.9292, DPAD 0.8202.
- Neural CC h1: BRAID 0.7888, DPAD 0.2196.

The reproduced BRAID behavior decoding is close to or better than the paper's synthetic values. Neural CC is lower than the paper's trigonometric Table 2 value in the compact one-system run, so the reproduction emphasizes the primary behavior and intrinsic-dynamics claims rather than exact neural readout matching.

## Current Milestone

`core_claim_plus`: job `320cd5db-db4` reproduced the central synthetic trigonometric-behavior comparison and an additional spiral intrinsic-dynamics setting. The official score file includes benefit forecasting metrics and intrinsic-dynamics constraint metrics.

## Current Turn Plan

Prepared a CPU-only follow-up evaluation job that exposes already-trained nonlinear-component diagnostics in `scoring/scores.json`. No retraining is needed; this only regenerates the artifact-based score file with the broader method filter.

## Remaining

Higher milestones would require reproducing more of the simulation matrix: additional random systems/folds, the trigonometric input-encoder simulation, and the paper's real NHP dataset experiments.

## Issues

The full NHP dataset reproduction is not attempted. The current environment targets the paper's synthetic core claim, which validates the algorithmic machinery before scaling.

## Deviations from Paper

The paper trains up to 2500 epochs with early stopping and reports 10 random systems with 2-fold CV. This reproduction uses one random synthetic system per scored synthetic setting and a shorter maximum epoch budget. The algorithmic procedure is unchanged: same input-driven system family, same predictor/generative BRAID computation, same staged optimization, and same forecasting/eigenvalue metrics.
