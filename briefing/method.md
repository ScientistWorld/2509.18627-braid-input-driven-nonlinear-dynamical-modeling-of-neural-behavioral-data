# Method (reference implementation)

The reference is BRAID (Vahidi, Sani & Shanechi), stage 1, as used in the paper's simulations. Code: `method/braid_model.py` and `method/train.py`. Entry point: `scripts/method.sh`.

The model learns an input-driven latent dynamical system in two complementary recurrent forms:

```text
predictor form    x_{k+1|k} = A(x_{k|k-1}) + K(y_k, u_k)           (infers the state from neural data and inputs)
generative form   x_{k+m|k} = A_fw(x_{k+m-1|k}) + K_fw(u_{k+m-1})   (propagates it without new neural data)
readouts          z_hat = C_z(x, u),  y_hat = C_y(x, u)
```

An m-step-ahead forecast runs the predictor RNN over the neural context, then the generative RNN for m - 1 more steps using only the measured inputs. The intrinsic dynamics are `A_fw`.

Learning (paper Sections 3.1-3.2, Appendix A.1):

- **Stage 1a**: learn `A`, `A_fw`, `K`, `K_fw` and `C_z` by minimizing the sum over m = 1..5 of the m-step-ahead behavior MSE.
- **Stage 1b**: freeze them, then learn `C_y` by minimizing the m-step-ahead neural MSE.

Settings follow Table A.2 and the "BRAID Nonlin C_z" configuration of Table 2:

- `C_z` is a one-hidden-layer ReLU MLP with 64 units; every other map is linear.
- The state dimension equals the ground truth.
- Adam, learning rate 1e-3, batch 32, sequences of 128 steps.
- Up to 2500 epochs per stage, with early stopping on the validation sequences (patience 200).
- Retry initialization, as provided by the paper's code (`init_attempts`, method-code tag `RTR<n>`): every system is fitted from 5 random initializations, and the attempt with the smallest stage-1a validation loss (the early-stopping measure) is kept. With a single initialization, about 40% of fits stall with an untrained `A_fw` and fall short of the paper's near-ideal Table 2 fits.

One model is trained per system. `method/train.py` stores the models of all systems of a dataset as batched parameter tensors. Each model has its own data, initialization, batch order, gradient clipping and early stopping, so this is the same computation as training them one by one.

Baselines (`scripts/baseline.sh`), trained the same way (including the 5 initialization attempts):

- `dpad`: no measured input anywhere (DPAD extended with the m-step loss);
- `linear_braid`: every map linear;
- `braid_no_fw`: no separate generative RNN; multi-step forecasts reuse the predictor RNN with the neural input set to its mean (paper Table A.3, row 2).
