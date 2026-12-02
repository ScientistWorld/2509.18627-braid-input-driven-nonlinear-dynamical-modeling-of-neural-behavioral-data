# Evaluation Targets

Every target below corresponds to metrics present in `scoring/scores_test.json` and `scoring/scores_train.json` for every method. Run `bash scripts/evaluate_train.sh` (public systems) or `bash scripts/evaluate_test.sh` (hidden test systems) after writing forecasts under `checkpoints/braid_synthetic/<method>/`.

## Primary: forecasting accuracy (benefit)

Tests whether the method forecasts behavior and neural activity of input-driven nonlinear systems from past neural activity and the measured inputs.

- **Metrics**: `behavior_cc_h1`, `behavior_cc_h4`, `behavior_cc_h8`, `behavior_cc_h16`, `neural_cc_h1`, `neural_cc_h4`, `neural_cc_h8`, `neural_cc_h16` (higher is better). Supporting: `behavior_r2_h*` and `neural_r2_h*` at the same steps (higher is better).
- **Experiments**: all four (`synthetic_trig_behavior`, `synthetic_spiral_intrinsic`, `synthetic_trig_behavior_lowdata`, `synthetic_spiral_intrinsic_lowdata`). `behavior_cc_h1` is the primary metric of the two trigonometric experiments.

## Primary / constraint: intrinsic dynamics (constraint)

Tests whether better forecasts come from input-aware dynamics that match the system's true input-free transition, rather than from folding input effects into the dynamics. This is the property the paper claims to preserve while improving forecasts.

- **Metric**: `log10_eigen_error` (lower is better). It is computed from the eigenvalues of the transition implied by the method's own neural forecast trajectories, clipped to [-3, 1].
- **Experiments**: all four. It is the primary metric of the two spiral experiments.

## Constraint: a valid forecast

A method must forecast at all. Missing, malformed or non-finite outputs, or a mean 1-step behavior or neural CC below 0.25, score the whole experiment at the worst value of every metric. Good intrinsic dynamics cannot compensate for absent forecasts.

## Headroom

The reference's forecast correlations sit within about 0.003 of the true-model ceiling, except data-limited spiral behavior (0.785 against 0.808). The forecasting metrics therefore mainly act as constraints: an improvement elsewhere must not cost forecasting accuracy. The room above the reference is in `log10_eigen_error`. The reference scores -2.38, -2.16, -1.73 and -1.45 (trig, spiral, trig low-data, spiral low-data) against a ceiling of -3, and the gap is largest in the data-limited regime.

The `*_lowdata` experiments use 8x less training data per system. They measure how forecasting and intrinsic-dynamics recovery hold up when data are scarce.

## Comparisons recorded for the reference

The reference (`braid`) is scored next to three baselines in every experiment:

- `dpad`: no measured input;
- `linear_braid`: all maps linear;
- `braid_no_fw`: no separate generative model for forecasting.

The paper's claims in its direction:

- the reference beats `dpad` and `linear_braid` on behavior forecasting in the trigonometric experiment;
- the reference beats `dpad` and `braid_no_fw` on `log10_eigen_error` in the spiral experiment (it does so in all four experiments).
