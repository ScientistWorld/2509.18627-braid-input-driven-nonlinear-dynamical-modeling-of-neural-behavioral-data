# Evaluation Targets

Every target listed here corresponds to metrics present in `scoring/scores.json`.

## Primary: synthetic_trig_behavior forecasting

Tests whether the method predicts behavior and neural activity in the trigonometric measured-input simulation.

- **Metrics**: `behavior_cc_h1`, `behavior_cc_h4`, `behavior_cc_h8`, `behavior_cc_h16`, `neural_cc_h1`, `neural_cc_h4`, `neural_cc_h8`, `neural_cc_h16`; higher is better.
- **Supporting metrics**: `behavior_r2_h1`, `behavior_r2_h4`, `behavior_r2_h8`, `behavior_r2_h16`, `neural_r2_h1`, `neural_r2_h4`, `neural_r2_h8`, `neural_r2_h16`; higher is better.
- **How to run**: `bash scripts/evaluate.sh checkpoints/braid_synthetic`.

## Primary: synthetic_spiral_intrinsic dynamics

Tests whether the method recovers the intrinsic transition in the spiral behavior-manifold simulation while preserving forecast quality.

- **Metric**: `log10_eigen_error`; lower is better.
- **Supporting metrics**: all behavior and neural CC/R2 horizon metrics in `scores.json`; higher is better.
- **How to run**: `bash scripts/evaluate.sh checkpoints/braid_synthetic`.

## Constraint: intrinsic dynamics preservation

Tests whether improved forecasts come from input-aware dynamics rather than from conflating measured-input effects with the intrinsic transition.

- **Metric**: `log10_eigen_error` in both scored experiments; lower is better.
- **How to run**: `bash scripts/evaluate.sh checkpoints/braid_synthetic`.

## Ablation: no-input reference comparison

Tests what breaks when the trigonometric behavior setting is scored with a reference model that lacks measured input access.

- **Metrics**: all `synthetic_trig_behavior` metrics for the no-input reference in `scores.json`, compared against the input-aware reproduced method in the same experiment. Forecasting metrics are better when higher; `log10_eigen_error` is better when lower.
- **How to run**: `bash scripts/evaluate.sh checkpoints/braid_synthetic`.
