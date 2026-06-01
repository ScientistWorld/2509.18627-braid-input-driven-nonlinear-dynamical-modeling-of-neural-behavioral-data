"""Synthetic input-driven neural-behavioral systems from BRAID Appendix A.4.

The generator follows equations A.11-A.12 of the paper: a latent dynamical
system is driven by a temporally structured measured input, neural activity is
a linear observation of the latent state and input, and behavior is produced by
a configurable nonlinear map.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np


@dataclass
class SyntheticDataset:
    y: np.ndarray
    z: np.ndarray
    u: np.ndarray
    x: np.ndarray
    true_A: np.ndarray
    config: Dict[str, float | int | str]


def _stable_matrix(rng: np.random.Generator, dim: int, radius: float) -> np.ndarray:
    a = rng.normal(size=(dim, dim))
    eig = np.linalg.eigvals(a)
    scale = max(np.max(np.abs(eig)), 1e-6)
    return (radius / scale) * a


def _standardize(a: np.ndarray) -> np.ndarray:
    return (a - a.mean(axis=(0, 1), keepdims=True)) / (a.std(axis=(0, 1), keepdims=True) + 1e-6)


def make_dataset(
    kind: str = "trig_behavior",
    seed: int = 0,
    n_sequences: int = 96,
    seq_len: int = 160,
    noise_std: float = 0.08,
) -> SyntheticDataset:
    """Generate a non-trivial BRAID simulation dataset.

    ``trig_behavior`` is the core Table 2-style setting: input affects latent
    dynamics linearly, neural observations are linear, and behavior applies the
    paper's sinusoidal nonlinearity f_Cz(nu)=a sin(nu_bar)+b nu_bar.
    ``trig_input`` keeps behavior linear but applies the sinusoidal nonlinearity
    to the input encoder f_B, matching Appendix A.4.3.
    """

    rng = np.random.default_rng(seed)
    if kind == "spiral":
        nx = ny = nu = 2
        nz = 2
    else:
        nx = ny = nz = nu = 1

    true_A = _stable_matrix(rng, nx, radius=0.82 if nx == 1 else 0.90)
    input_A = _stable_matrix(rng, nu, radius=0.92)
    b = rng.normal(scale=0.75, size=(nx, nu))
    cy = rng.normal(scale=1.0, size=(ny, nx))
    dy = rng.normal(scale=0.15, size=(ny, nu))
    cz = rng.normal(scale=1.0, size=(nz if kind != "spiral" else 1, nx))
    dz = rng.normal(scale=0.1, size=(nz, nu))
    cu = rng.normal(scale=1.0, size=(nu, nu))
    if kind == "trig_behavior":
        # Keep the Table-2 stress test genuinely nonlinear: behavior should be
        # dominated by a sinusoidal latent readout, not by a direct linear input
        # term or a near-monotone local segment of the sine.
        cz = np.sign(cz + 1e-6) * (1.8 + np.abs(cz))
        dz = np.zeros_like(dz)

    x = np.zeros((n_sequences, seq_len, nx), dtype=np.float32)
    xu = np.zeros((n_sequences, seq_len, nu), dtype=np.float32)
    u = np.zeros((n_sequences, seq_len, nu), dtype=np.float32)
    y = np.zeros((n_sequences, seq_len, ny), dtype=np.float32)
    z = np.zeros((n_sequences, seq_len, nz), dtype=np.float32)

    for s in range(n_sequences):
        x_s = rng.normal(scale=0.4, size=nx)
        xu_s = rng.normal(scale=0.5, size=nu)
        for t in range(seq_len):
            xu_s = input_A @ xu_s + rng.normal(scale=0.45, size=nu)
            u_t = cu @ xu_s + rng.normal(scale=0.03, size=nu)
            if kind == "trig_input":
                bu = 1.2 * np.sin(b @ u_t) + 0.25 * (b @ u_t)
            else:
                bu = b @ u_t
            x_s = true_A @ x_s + bu + rng.normal(scale=0.06, size=nx)
            y_t = cy @ x_s + dy @ u_t + rng.normal(scale=noise_std, size=ny)
            nu_lat = cz @ x_s
            if kind == "spiral":
                v = 2.5 * np.tanh(nu_lat[0])
                z_t = np.array([0.5 * v * np.cos(v), 0.5 * v * np.sin(v)]) + dz @ u_t
            elif kind == "trig_behavior":
                nu_bar = 3.4 * np.tanh(0.8 * nu_lat)
                z_t = 1.55 * np.sin(nu_bar) + 0.05 * nu_bar + dz @ u_t
            elif kind == "trig_input":
                z_t = nu_lat + dz @ u_t
            else:
                raise ValueError(f"unknown synthetic kind: {kind}")
            z_t = z_t + rng.normal(scale=noise_std, size=nz)
            x[s, t], xu[s, t], u[s, t], y[s, t], z[s, t] = x_s, xu_s, u_t, y_t, z_t

    y = _standardize(y).astype(np.float32)
    z = _standardize(z).astype(np.float32)
    u = _standardize(u).astype(np.float32)
    return SyntheticDataset(
        y=y,
        z=z,
        u=u,
        x=x.astype(np.float32),
        true_A=true_A.astype(np.float32),
        config={"kind": kind, "seed": seed, "n_sequences": n_sequences, "seq_len": seq_len},
    )
