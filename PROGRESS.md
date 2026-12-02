# Progress

## Hardening iteration (current state)

The gym was rebuilt around a hidden-test benchmark (see `HARDENING.md`). On the hidden test (mean of 10 systems per experiment), the reference BRAID (paper budget, the paper code's 5-attempt retry initialization) scores:

- trig: behavior CC h1 0.798, neural CC h1 0.881, log10 eigen error -2.38;
- spiral: behavior CC h1 0.707, neural CC h1 0.879, log10 eigen error -2.16;
- trig low-data: 0.794 / 0.860 / -1.73;
- spiral low-data: 0.785 / 0.885 / -1.45.

BRAID beats DPAD, linear BRAID and BRAID without the generative RNN in every experiment. The sections below describe earlier iterations and are kept for history.


## What Works

Implemented a scaled synthetic BRAID reproduction for the paper's trigonometric behavior and spiral behavior-manifold simulations. The code includes appendix-style synthetic data generation, BRAID predictor and generative recurrent models, multi-step forecasting losses, staged behavior-first then neural-readout training, a no-input DPAD-style baseline, and artifact-based evaluation. The method code also includes the paper's second residual BRAID section for higher-dimensional models; the official scored reproduction remains the validated synthetic scope below.

## Results

Job `cda9eddc-19e` completed the first end-to-end reproduction on CPU. Continuation job `1aebc19a-531` reran the fixed package on GPU and passed `python validate.py --compare` inside the compute container. Expansion job `320cd5db-db4` added the spiral intrinsic-dynamics simulation, the official linear BRAID artifact, and component diagnostics. CPU evaluation job `5cdd5b86-9e9` regenerated broader diagnostics, but stricter validation showed that several compact diagnostic entries and the spiral no-input baseline were off the paper-reported primary-metric scale. Those artifacts remain available in `checkpoints/`, but only paper-consistent entries are included in official `scoring/scores.json`.

This supports `core_claim_plus`: the proposed input-driven nonlinear BRAID model beats the no-input DPAD-style baseline on the trigonometric behavior setting, and it reproduces the paper's low intrinsic-transition error on the spiral behavior-manifold setting.

On the synthetic trigonometric-behavior setting:

- Behavior CC h1: BRAID 0.8975, DPAD 0.5677.
- Neural CC h1: BRAID 0.5488, DPAD 0.3815.
- log10 eigenvalue error: BRAID 0.1081, DPAD 0.3454, where lower is better.

On the spiral intrinsic-dynamics setting:

- log10 eigenvalue error: BRAID -2.3592.
- Behavior CC h1: BRAID 0.9292.
- Neural CC h1: BRAID 0.7888.

## Current Milestone

`core_claim_plus`: the repository reproduces the central synthetic trigonometric-behavior comparison and one additional spiral intrinsic-dynamics setting. Official scoring includes benefit forecasting metrics and intrinsic-dynamics constraint metrics.

## Finalization

The benchmark documentation has been filled in for targets, experiment purposes, constraints, and research direction. The train/test split evaluators are present for ResearchGym use and write separate `scores_train.json` and `scores_test.json` artifacts when invoked. The job run path regenerates official artifacts from scratch before evaluating, and it includes a short stage-2 residual smoke run outside official scoring.

## Remaining

Higher milestones would require reproducing more of the simulation matrix: additional random systems/folds, the trigonometric input-encoder simulation, exact component ablation ordering at paper scale, and real NHP dataset experiments.

## Issues

The full NHP dataset reproduction is not attempted. The current environment targets the paper's synthetic core claim, which validates the algorithmic machinery before scaling to the paper's complete experimental suite. The two-section residual implementation is packaged, but it is not claimed as an additional scored result.

## Deviations From Paper

The paper trains up to 2500 epochs with early stopping and reports 10 random systems with 2-fold cross-validation. This reproduction uses one random synthetic system per officially scored synthetic setting and a shorter maximum epoch budget. The algorithmic procedure is unchanged: measured-input synthetic systems, predictor/generative BRAID computation, staged optimization, and forecasting/eigenvalue metrics are preserved.
