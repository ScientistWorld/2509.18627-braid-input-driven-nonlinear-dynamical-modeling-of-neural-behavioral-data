# Progress

## What Works

Implemented a scaled synthetic BRAID reproduction for the paper's trigonometric behavior simulation. The code includes equation A.11/A.12 data generation, BRAID predictor and generative RNNs, multi-step forecasting losses, staged behavior-first then neural-readout training, and linear/no-input baselines.

## Results

Job `cda9eddc-19e` completed the end-to-end reproduction on CPU and wrote `scoring/scores.json`, proving that the method and evaluator run end-to-end.

On the synthetic trigonometric-behavior setting, the proposed BRAID variant outperformed the no-input DPAD and linear BRAID baselines:

- Behavior CC h1: BRAID 0.8892, linear BRAID 0.8579, DPAD 0.5651.
- Neural CC h1: BRAID 0.5355, linear BRAID 0.4327, DPAD 0.3810.
- log10 eigenvalue error: BRAID 0.1892, linear BRAID 0.2366, DPAD 0.3449, where lower is better.

The validator rejected this result for `core_claim` because the reproduced linear BRAID baseline was far stronger than the paper's Table 2 baseline, indicating that the scaled synthetic data was too close to linear. The generator has been updated to make the trigonometric behavior readout dominate the task, and the pipeline needs to be rerun.

## Remaining

Rerun the corrected synthetic trigonometric-behavior experiment and inspect `scoring/scores.json`. Higher milestones would then require reproducing more of the simulation matrix: additional random systems/folds, the spiral manifold, the trigonometric input-encoder simulation, and the paper's real NHP dataset experiments.

## Issues

The full NHP dataset reproduction is not attempted. The current environment targets the paper's synthetic core claim, which validates the algorithmic machinery before scaling.

## Deviations from Paper

The paper trains up to 2500 epochs with early stopping and reports 10 random systems with 2-fold CV. The initial reproduction uses one random synthetic system and a shorter maximum epoch budget for a first compute submission. The algorithmic procedure is unchanged: same input-driven system family, same predictor/generative BRAID computation, same staged optimization, and same forecasting/eigenvalue metrics.
