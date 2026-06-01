# Paper's Method

How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

<!-- What is the paper's main contribution? -->

## Approach

<!-- How does the paper solve the problem? Key ideas, architecture, algorithm. -->

## Main Claims

<!-- What are the paper's central claims? Which are primary vs. secondary? -->
# Method

BRAID learns an input-driven nonlinear latent dynamical model with two complementary recurrent forms.

The predictor-form RNN updates inferred latent state from neural observations and measured inputs:

```text
x_{k+1|k} = A(x_{k|k-1}) + K(y_k, u_k)
```

The generative-form RNN forecasts the latent state without new neural observations, using only future measured inputs:

```text
x_{k+m|k} = A_fw(x_{k+m-1|k}) + K_fw(u_{k+m-1})
```

Both forms are trained through multi-step-ahead neural-behavioral MSE losses. Transformations may be linear or one-hidden-layer ReLU MLPs with 64 hidden units.

The reproduction implements BRAID stage 1, which prioritizes behaviorally relevant neural dynamics. Stage 1a learns `A`, `K`, `A_fw`, `K_fw`, and `C_z` from behavior forecasting losses. Stage 1b freezes those dynamics and learns `C_y` from neural forecasting losses. This is sufficient for the paper's low-dimensional synthetic simulations where the state dimension equals the ground-truth behaviorally relevant dimension.

Baselines are linear BRAID, which keeps the same staged predictor/generative structure but uses linear maps, and a DPAD-style no-input model, which removes measured inputs from the recurrent encoders and decoders.
