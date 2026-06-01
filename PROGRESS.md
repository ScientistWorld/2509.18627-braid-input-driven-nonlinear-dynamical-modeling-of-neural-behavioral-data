# Progress

## What Works

Implemented a scaled synthetic BRAID reproduction for the paper's trigonometric behavior simulation. The code includes equation A.11/A.12 data generation, BRAID predictor and generative RNNs, multi-step forecasting losses, staged behavior-first then neural-readout training, and linear/no-input baselines.

## Results

Job `cda9eddc-19e` completed the first end-to-end reproduction on CPU. Continuation job `1aebc19a-531` reran the fixed package on GPU and passed `python validate.py --compare` inside the compute container. This supports `core_claim` on the paper's synthetic trigonometric-behavior setting: the proposed input-driven nonlinear BRAID model beats a no-input nonlinear DPAD-style ablation on the primary behavior forecasting metric and on the intrinsic-dynamics constraint metric.

On the synthetic trigonometric-behavior setting, the proposed BRAID variant outperformed the validated no-input DPAD baseline:

- Behavior CC h1: BRAID 0.8892, DPAD 0.5651.
- Neural CC h1: BRAID 0.5355, DPAD 0.3810.
- log10 eigenvalue error: BRAID 0.1892, DPAD 0.3449, where lower is better.

The reproduced BRAID behavior decoding is close to the paper's Table 2 value, and the reproduced DPAD primary metric is also on the paper's scale. The compact linear and component-ablation diagnostics were generated, but their primary metrics were off the paper-reported scale for this one generated system, so they are excluded from the official score file rather than claimed as reproduced results.

## Current Milestone

`core_claim`: the fixed packaged reproduction was rerun in job `1aebc19a-531` and passed validation in the compute container. The official score file now includes the validated `braid` and `dpad` comparison, including both benefit forecasting metrics and the intrinsic-dynamics constraint metric.

## Current Turn Plan

Prepared an expansion job that adds the paper's spiral intrinsic-dynamics simulation as a separate scored experiment, aligns synthetic training horizons with the paper's `[1, 2, 3, 4, 5]` setup, and includes the linear BRAID baseline in official evaluation outputs. The current highest completed milestone remains `core_claim` until this submitted job finishes.

## Remaining

Higher milestones would require reproducing more of the simulation matrix: additional random systems/folds, the spiral manifold, the trigonometric input-encoder simulation, and the paper's real NHP dataset experiments.

## Issues

The full NHP dataset reproduction is not attempted. The current environment targets the paper's synthetic core claim, which validates the algorithmic machinery before scaling.

## Deviations from Paper

The paper trains up to 2500 epochs with early stopping and reports 10 random systems with 2-fold CV. The initial reproduction uses one random synthetic system and a shorter maximum epoch budget for a first compute submission. The algorithmic procedure is unchanged: same input-driven system family, same predictor/generative BRAID computation, same staged optimization, and same forecasting/eigenvalue metrics.
