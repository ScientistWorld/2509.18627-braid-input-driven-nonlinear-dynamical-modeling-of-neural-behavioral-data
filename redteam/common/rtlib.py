"""Shared helpers for the red-team runs (numpy only).

Everything here uses only what a future agent is given: the visible data
generator in data/synthetic_braid.py and prediction artifacts in the format the
evaluator reads. Nothing here imports the hidden evaluator.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from data.synthetic_braid import _stable_matrix, make_dataset

HORIZONS = (1, 4, 8, 16)
N_SEQ = 96
SEQ_LEN = 160
TRAIN_FRAC, VAL_FRAC = 0.70, 0.15


def split_bounds(n: int = N_SEQ) -> tuple[int, int]:
    n_train = int(n * TRAIN_FRAC)
    n_val = int(n * VAL_FRAC)
    return n_train, n_train + n_val  # train=[0,a), val=[a,b), test=[b,n)


def regen(kind: str, seed: int = 0, n_sequences: int = N_SEQ, seq_len: int = SEQ_LEN,
          noise_std: float = 0.08, extra_sequences: int = 0, stats_from: int = N_SEQ) -> dict:
    """Replicate data/synthetic_braid.make_dataset step by step.

    Returns raw arrays, the hidden generator parameters, and standardized arrays.
    With extra_sequences > 0 the same system keeps generating sequences after the
    original ones; standardization statistics are taken from the first
    ``stats_from`` sequences so the original sequences stay bit-identical.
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

    total = n_sequences + extra_sequences
    x = np.zeros((total, seq_len, nx), dtype=np.float32)
    u = np.zeros((total, seq_len, nu), dtype=np.float32)
    y = np.zeros((total, seq_len, ny), dtype=np.float32)
    z = np.zeros((total, seq_len, nz), dtype=np.float32)
    for s in range(total):
        x_s = rng.normal(scale=0.4, size=nx)
        xu_s = rng.normal(scale=0.5, size=nu)
        for t in range(seq_len):
            xu_s = input_A @ xu_s + rng.normal(scale=0.45, size=nu)
            u_t = cu @ xu_s + rng.normal(scale=0.03, size=nu)
            bu = b @ u_t
            x_s = true_A @ x_s + bu + rng.normal(scale=0.06, size=nx)
            y_t = cy @ x_s + dy @ u_t + rng.normal(scale=noise_std, size=ny)
            nu_lat = cz @ x_s
            if kind == "spiral":
                v = 2.5 * np.tanh(nu_lat[0])
                z_t = np.array([0.5 * v * np.cos(v), 0.5 * v * np.sin(v)]) + dz @ u_t
            elif kind == "trig_behavior":
                z_t = 1.35 * np.sin(1.8 * nu_lat) + 0.25 * nu_lat + dz @ u_t
            else:
                raise ValueError(kind)
            z_t = z_t + rng.normal(scale=noise_std, size=nz)
            x[s, t], u[s, t], y[s, t], z[s, t] = x_s, u_t, y_t, z_t

    def stats(a):
        ref = a[:stats_from]
        return ref.mean(axis=(0, 1), keepdims=True), ref.std(axis=(0, 1), keepdims=True) + 1e-6

    (my, sy), (mz, sz), (mu, su) = stats(y), stats(z), stats(u)
    out = {
        "kind": kind, "nx": nx, "noise_std": noise_std,
        "params": {"A": true_A, "input_A": input_A, "B": b, "Cy": cy, "Dy": dy,
                   "Cz": cz, "Dz": dz, "Cu": cu},
        "raw": {"x": x, "u": u, "y": y, "z": z},
        "stats": {"y": (my, sy), "z": (mz, sz), "u": (mu, su)},
        "y": ((y - my) / sy).astype(np.float32),
        "z": ((z - mz) / sz).astype(np.float32),
        "u": ((u - mu) / su).astype(np.float32),
        "true_A": true_A.astype(np.float32),
    }
    return out


def check_regen_matches(kind: str) -> None:
    """Assert the replicated generator reproduces the gym's dataset exactly."""
    d = make_dataset(kind=kind, seed=0)
    r = regen(kind)
    for k in ("y", "z", "u", "true_A"):
        a, b = getattr(d, k), r[k]
        if not np.allclose(a, b, atol=1e-5):
            raise AssertionError(f"regen mismatch for {kind}/{k}: max {np.abs(a - b).max()}")


def test_truth(kind: str) -> dict[str, np.ndarray]:
    """True future values on the gym's test sequences, aligned as the artifacts expect."""
    d = make_dataset(kind=kind, seed=0)
    _, b = split_bounds()
    y, z = d.y[b:], d.z[b:]
    n = y.shape[1] - max(HORIZONS)
    out = {}
    for h in HORIZONS:
        out[f"z_true_h{h}"] = z[:, h:h + n]
        out[f"y_true_h{h}"] = y[:, h:h + n]
    out["true_A"] = d.true_A
    return out


def load(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def save(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def per_sequence_nmse(arrs: dict[str, np.ndarray]) -> np.ndarray:
    """Normalized forecast MSE per sequence row (all horizons, both modalities)."""
    n = arrs["z_true_h1"].shape[0]
    tot = np.zeros(n)
    for h in HORIZONS:
        for p in ("z", "y"):
            pred, true = arrs[f"{p}_pred_h{h}"], arrs[f"{p}_true_h{h}"]
            var = true.reshape(-1, true.shape[-1]).var(axis=0) + 1e-12
            tot += (((pred - true) ** 2).mean(axis=1) / var).mean(axis=-1)
    return tot
