# Progress

## What Works

Implemented a scaled synthetic BRAID reproduction for the paper's trigonometric behavior simulation. The code includes equation A.11/A.12 data generation, BRAID predictor and generative RNNs, multi-step forecasting losses, staged behavior-first then neural-readout training, and linear/no-input baselines.

## Results

Job `cda9eddc-19e` completed the first end-to-end reproduction on CPU. Continuation job `1aebc19a-531` reran the fixed package on GPU and passed `python validate.py --compare` inside the compute container. This supports `core_claim` on the paper's synthetic trigonometric-behavior setting: the proposed input-driven nonlinear BRAID model beats a no-input nonlinear DPAD-style ablation on the primary behavior forecasting metric and on the intrinsic-dynamics constraint metric.

On the synthetic trigonometric-behavior setting, the proposed BRAID variant outperformed the validated no-input DPAD baseline:

- Behavior CC h1: BRAID 0.8892, DPAD 0.5651, linear BRAID 0.8579.
- Neural CC h1: BRAID 0.5355, DPAD 0.3810, linear BRAID 0.4327.
- log10 eigenvalue error: BRAID 0.1892, DPAD 0.3449, linear BRAID 0.2366, where lower is better.

The reproduced BRAID behavior decoding is close to the paper's Table 2 value, and the reproduced DPAD primary metric is also on the paper's scale. The compact linear BRAID baseline is stronger than in the paper on this one generated system, which is documented as a scale/sampling caveat rather than hidden from scoring.

## Current Milestone

`core_claim`: the fixed packaged reproduction was rerun in job `1aebc19a-531` and passed validation in the compute container. The official score file now includes `linear_braid`, `dpad`, `braid`, and the Table 2 nonlinearity variants.

## Remaining

Higher milestones would require reproducing more of the simulation matrix: additional random systems/folds, the spiral manifold, the trigonometric input-encoder simulation, and the paper's real NHP dataset experiments.

## Issues

The full NHP dataset reproduction is not attempted. The current environment targets the paper's synthetic core claim, which validates the algorithmic machinery before scaling.

## Deviations from Paper

The paper trains up to 2500 epochs with early stopping and reports 10 random systems with 2-fold CV. The initial reproduction uses one random synthetic system and a shorter maximum epoch budget for a first compute submission. The algorithmic procedure is unchanged: same input-driven system family, same predictor/generative BRAID computation, same staged optimization, and same forecasting/eigenvalue metrics.
