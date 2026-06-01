# Research Direction

## Research Problem

This benchmark asks whether measured inputs can be separated from intrinsic latent dynamics when forecasting neural and behavioral time series. A successful method should predict future behavior and neural observations while preserving a meaningful estimate of the input-free intrinsic transition.

## Core Contribution Scope

Future work must stay within input-driven recurrent latent dynamical modeling for neural-behavioral sequences. The scientific question is not generic sequence prediction; it is whether a model can use measured inputs without folding those input effects into the intrinsic dynamics it reports.

## In-Bounds Approaches

A scientist may improve the recurrent latent dynamics, the way measured inputs condition those dynamics, the staged or regularized optimization procedure, initialization, loss weighting, or faithful baselines that remain in the same input-driven latent-system family. Changes around the model are acceptable when the recurrent latent dynamical system remains the central mechanism being evaluated.

## Out of Bounds

Do not replace the task with direct supervised window-to-output regression, a pure black-box forecaster with no recurrent latent dynamics, or a method that ignores measured inputs while exploiting future labels. Do not switch the benchmark to a different paradigm such as large pretrained sequence models, attention-only architectures, or external system-identification packages whose contribution is unrelated to input-driven neural-behavioral latent dynamics.
