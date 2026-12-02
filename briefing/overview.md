# Overview

The task is to forecast neural activity and behavior of input-driven nonlinear dynamical systems from past neural activity and measured inputs. The forecasts must follow the systems' true input-free (intrinsic) dynamics.

The benchmark reproduces the paper's synthetic simulations (Appendix A.4): a trigonometric behavior readout (1-D latent) and a spiral behavior manifold (2-D latent), each scored as the mean over 10 hidden random systems. A data-limited version of each (8x less training data per system) is scored as well. The reference's forecast correlations are close to the true-model ceiling; its recovery of the intrinsic dynamics is not (log10 eigenvalue error about -2.2 to -2.4 at paper-scale data and -1.4 to -1.7 with scarce data, against a ceiling of -3).

The reference method is BRAID stage 1 with 5 initialization attempts per system (`briefing/method.md`). Its baselines are DPAD-style no-input forecasting, linear BRAID, and BRAID without the separate generative RNN. The data layout, output format and metrics are in `briefing/evaluation.md`. The rules are in `scoring/CONSTRAINTS.md`.
