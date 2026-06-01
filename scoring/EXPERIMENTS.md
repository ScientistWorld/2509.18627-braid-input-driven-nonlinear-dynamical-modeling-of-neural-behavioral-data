# Experiment Overview

Each heading below matches one experiment key in `scoring/scores.json`.

## synthetic_spiral_intrinsic

This experiment tests whether a method can recover intrinsic latent dynamics in a nonlinear behavior-manifold setting while still forecasting future behavioral and neural observations. It is intended to catch methods that fit observable outputs but fail to preserve the input-free dynamics that the paper treats as scientifically meaningful.

## synthetic_trig_behavior

This experiment tests whether a method can forecast nonlinear behavior and neural activity in a measured-input dynamical system. It also includes the no-input recurrent baseline comparison so improvements in output forecasting can be judged alongside the constraint that intrinsic dynamics should not simply absorb measured-input effects.
