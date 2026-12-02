# Experiment Overview

Each heading matches one experiment key in `scoring/scores_test.json` (hidden test systems) and `scoring/scores_train.json` (public systems). Every experiment is the mean over its random systems. Each system is a separate problem, fitted on its own training data. All experiments report the same metrics: behavior and neural forecast correlation and R² at steps 1, 4, 8 and 16, and `log10_eigen_error`. A well-fitted model's forecast correlations approach the limit set by the systems' noise. So the experiments mainly separate methods by how precisely their forecasts follow the true intrinsic dynamics, with forecasting accuracy as the property that must not be lost.

## synthetic_trig_behavior

One-dimensional input-driven systems whose behavior is a strongly nonlinear (sinusoidal) function of the latent state. The experiment tests whether a method uses the measured input and captures the nonlinear behavior readout. Methods that ignore the input, or that model behavior linearly, forecast much worse. It also checks that the step-to-step evolution of the neural forecasts follows the system's true intrinsic transition rather than input-driven structure. Paper-scale training data per system.

## synthetic_spiral_intrinsic

Two-dimensional input-driven systems (oscillatory or real-mode) whose behavior lies on a spiral manifold. The primary question is whether a method recovers the input-free intrinsic dynamics, read off its own neural forecast trajectories, while still forecasting behavior on the nonlinear manifold and the neural activity. It catches methods that fit short-horizon observations but evolve their forecasts with the wrong dynamics. Paper-scale training data per system.

## synthetic_trig_behavior_lowdata

Same kind of systems and metrics as `synthetic_trig_behavior`, on other random systems, with 8x less training data per system (32 training and 8 validation sequences). It measures how much of the forecasting accuracy and intrinsic-dynamics recovery a method keeps when data are scarce, as they are in neural recordings.

## synthetic_spiral_intrinsic_lowdata

Same kind of systems and metrics as `synthetic_spiral_intrinsic`, on other random systems, with 8x less training data per system. It measures sample efficiency of intrinsic-dynamics recovery and manifold forecasting.
