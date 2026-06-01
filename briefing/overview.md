# Overview

BRAID models neural and behavioral time series as an input-driven nonlinear latent dynamical system. Its key distinction is learning both a predictor RNN for state inference from neural activity and measured inputs, and a separate generative RNN for multi-step forecasting using future measured inputs.

This reproduction focuses on the paper's synthetic trigonometric behavior and spiral behavior-manifold simulations. It evaluates behavior forecasting, neural forecasting, and recovery of intrinsic input-free dynamics from saved prediction artifacts.

The reproduced `core_claim_plus` scope shows that the proposed method outperforms a no-input reference on the trigonometric behavior setting and recovers the intrinsic transition on the spiral setting. The full NHP experiments and the complete simulation matrix are documented as remaining work.
