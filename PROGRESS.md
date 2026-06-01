# Progress

## What Works

Implemented a scaled synthetic BRAID reproduction for the paper's trigonometric behavior simulation. The code includes equation A.11/A.12 data generation, BRAID predictor and generative RNNs, multi-step forecasting losses, staged behavior-first then neural-readout training, and linear/no-input baselines.

## Results

No compute job results yet. `scoring/reference.json` contains Table 2 and Table A.3 reference values for the core synthetic claim.

## Remaining

Run the submitted reproduction job, inspect `scoring/scores.json`, and iterate if BRAID does not beat the linear and no-input baselines or if the intrinsic-dynamics metric is poor.

## Issues

The full NHP dataset reproduction is not attempted yet. The current target is the paper's synthetic core claim, which is sufficient to validate the algorithmic machinery before scaling.

## Deviations from Paper

The paper trains up to 2500 epochs with early stopping and reports 10 random systems with 2-fold CV. The initial reproduction uses one random synthetic system and a shorter maximum epoch budget for a first compute submission. The algorithmic procedure is unchanged: same input-driven system family, same predictor/generative BRAID computation, same staged optimization, and same forecasting/eigenvalue metrics.
