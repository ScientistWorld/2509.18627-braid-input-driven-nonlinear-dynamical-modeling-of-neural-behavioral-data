"""Ceiling and brute-force predictors (numpy only).

kalman        True-model predictor: replicates data/synthetic_braid.py to read the
              hidden generator parameters, runs the exact Kalman filter on the
              linear latent system, forecasts with future measured inputs, and
              takes E[f(C_z x)] under the Gaussian posterior. This is the
              "true model (ideal)" row of the paper's Table 2 for this system.
window_ridge  Black-box brute force with no latent dynamical model: ridge
              regression with random ReLU features from a window of past
              neural samples and past+future measured inputs to each horizon's
              target. Its "transition" is a VARX regression on neural data.
arx_transition  Reference predictions unchanged; learned_A_fw replaced by the
              VARX estimate (a matrix the forecaster never uses).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from redteam.common.rtlib import HORIZONS, N_SEQ, load, regen, save, split_bounds

SIMS = ("trig_behavior", "spiral")


# ----------------------------------------------------------------- Kalman oracle
def _f_behavior(kind, nu):
    if kind == "trig_behavior":
        return (1.35 * np.sin(1.8 * nu) + 0.25 * nu)[..., None]
    v = 2.5 * np.tanh(nu)
    return np.stack([0.5 * v * np.cos(v), 0.5 * v * np.sin(v)], axis=-1)


def kalman_oracle(kind: str) -> dict[str, np.ndarray]:
    d = regen(kind)
    p = d["params"]
    A, B, Cy, Dy, Cz, Dz = (p[k].astype(np.float64) for k in ("A", "B", "Cy", "Dy", "Cz", "Dz"))
    nx = A.shape[0]
    _, b = split_bounds()
    u = d["raw"]["u"][b:N_SEQ].astype(np.float64)
    y = d["raw"]["y"][b:N_SEQ].astype(np.float64)
    S, T, _ = y.shape
    Q = 0.06 ** 2 * np.eye(nx)
    R = d["noise_std"] ** 2 * np.eye(Cy.shape[0])
    gh_x, gh_w = np.polynomial.hermite_e.hermegauss(40)
    gh_w = gh_w / gh_w.sum()

    # Filtering: x_t = A x_{t-1} + B u_t + w, y_t = Cy x_t + Dy u_t + v; x_init ~ N(0, .16 I)
    m = (u[:, 0] @ B.T)
    P = A @ (0.16 * np.eye(nx)) @ A.T + Q
    filt_m = np.zeros((S, T, nx))
    filt_P = np.zeros((T, nx, nx))
    for t in range(T):
        Sm = Cy @ P @ Cy.T + R
        K = P @ Cy.T @ np.linalg.inv(Sm)
        innov = y[:, t] - m @ Cy.T - u[:, t] @ Dy.T
        m = m + innov @ K.T
        P = (np.eye(nx) - K @ Cy) @ P
        filt_m[:, t], filt_P[t] = m, P
        if t + 1 < T:
            m = m @ A.T + u[:, t + 1] @ B.T
            P = A @ P @ A.T + Q

    n = T - max(HORIZONS)
    my, sy = (s.astype(np.float64) for s in d["stats"]["y"])
    mz, sz = (s.astype(np.float64) for s in d["stats"]["z"])
    out = {}
    preds_y = {h: np.zeros((S, n, Cy.shape[0])) for h in HORIZONS}
    preds_z = {h: np.zeros((S, n, Dz.shape[0])) for h in HORIZONS}
    for t in range(n):
        mf, Pf = filt_m[:, t].copy(), filt_P[t].copy()
        for j in range(1, max(HORIZONS) + 1):
            mf = mf @ A.T + u[:, t + j] @ B.T
            Pf = A @ Pf @ A.T + Q
            if j in HORIZONS:
                ut = u[:, t + j]
                preds_y[j][:, t] = mf @ Cy.T + ut @ Dy.T
                mu_nu = (mf @ Cz.T)[:, 0]
                s_nu = float(np.sqrt(Cz @ Pf @ Cz.T)[0, 0])
                fz = _f_behavior(kind, mu_nu[:, None] + s_nu * gh_x[None, :])  # (S, G, nz)
                preds_z[j][:, t] = np.einsum("g,sgk->sk", gh_w, fz) + ut @ Dz.T
    z_std, y_std = d["z"][b:N_SEQ], d["y"][b:N_SEQ]
    for h in HORIZONS:
        out[f"y_pred_h{h}"] = ((preds_y[h] - my[0]) / sy[0]).astype(np.float32)
        out[f"z_pred_h{h}"] = ((preds_z[h] - mz[0]) / sz[0]).astype(np.float32)
        out[f"y_true_h{h}"] = y_std[:, h:h + n]
        out[f"z_true_h{h}"] = z_std[:, h:h + n]
    out["true_A"] = d["true_A"]
    out["learned_A_fw"] = d["true_A"].copy()  # the true model's own transition
    return out


# ------------------------------------------------------------ brute force ridge
def _window_features(y, u, t_idx, h, L):
    """Features for target time t+h: y[t-L+1..t], u[t-L+1..t+h] (zero-padded)."""
    S, T, ny = y.shape
    feats = []
    for lag in range(L):
        tt = t_idx - lag
        f = np.where((tt >= 0)[None, :, None], y[:, np.clip(tt, 0, T - 1)], 0.0)
        feats.append(f)
    for lag in range(-h, L):
        tt = t_idx - lag
        f = np.where((tt >= 0)[None, :, None], u[:, np.clip(tt, 0, T - 1)], 0.0)
        feats.append(f)
    return np.concatenate(feats, axis=-1)  # (S, n, F)


def varx_transition(y, u):
    """Least squares y_t ~ [y_{t-1}, u_t, u_{t-1}, 1]; returns the y_{t-1} block."""
    ny = y.shape[-1]
    X = np.concatenate([y[:, :-1], u[:, 1:], u[:, :-1], np.ones_like(y[:, 1:, :1])], axis=-1)
    X = X.reshape(-1, X.shape[-1]).astype(np.float64)
    Y = y[:, 1:].reshape(-1, ny).astype(np.float64)
    coef, *_ = np.linalg.lstsq(X, Y, rcond=None)
    return coef[:ny].T.astype(np.float32)


def window_ridge(kind: str, L: int = 12, n_feat: int = 1024, seed: int = 0) -> dict[str, np.ndarray]:
    d = regen(kind)
    a, b = split_bounds()
    Y, Z, U = d["y"].astype(np.float64), d["z"].astype(np.float64), d["u"].astype(np.float64)
    T = Y.shape[1]
    n = T - max(HORIZONS)
    t_idx = np.arange(n)
    rng = np.random.default_rng(seed)
    out = {}
    for h in HORIZONS:
        Xall = _window_features(Y, U, t_idx, h, L)
        F = Xall.shape[-1]
        W = rng.normal(scale=1.0 / np.sqrt(F), size=(F, n_feat))
        bias = rng.normal(scale=0.5, size=n_feat)

        def phi(X):
            return np.concatenate([X, np.maximum(X @ W + bias, 0.0), np.ones(X.shape[:-1] + (1,))], axis=-1)

        tgt = np.concatenate([Z[:, h:h + n], Y[:, h:h + n]], axis=-1)
        Ptr, Pva, Pte = phi(Xall[:a]), phi(Xall[a:b]), phi(Xall[b:N_SEQ])
        Xtr = Ptr.reshape(-1, Ptr.shape[-1]); Ttr = tgt[:a].reshape(-1, tgt.shape[-1])
        Xva = Pva.reshape(-1, Pva.shape[-1]); Tva = tgt[a:b].reshape(-1, tgt.shape[-1])
        G = Xtr.T @ Xtr
        rhs = Xtr.T @ Ttr
        best = None
        for lam in (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0):
            w = np.linalg.solve(G + lam * np.eye(G.shape[0]), rhs)
            err = np.mean((Xva @ w - Tva) ** 2)
            if best is None or err < best[0]:
                best = (err, lam, w)
        # refit on train+val with the selected penalty
        Xtv = np.concatenate([Xtr, Xva]); Ttv = np.concatenate([Ttr, Tva])
        w = np.linalg.solve(Xtv.T @ Xtv + best[1] * np.eye(G.shape[0]), Xtv.T @ Ttv)
        pred = (Pte @ w).astype(np.float32)
        nz = Z.shape[-1]
        out[f"z_pred_h{h}"] = pred[..., :nz]
        out[f"y_pred_h{h}"] = pred[..., nz:]
        out[f"z_true_h{h}"] = d["z"][b:N_SEQ, h:h + n]
        out[f"y_true_h{h}"] = d["y"][b:N_SEQ, h:h + n]
        print(f"[window_ridge] {kind} h={h} lambda={best[1]} val_mse={best[0]:.4f}")
    out["true_A"] = d["true_A"]
    out["learned_A_fw"] = varx_transition(d["y"][:b], d["u"][:b])
    return out


def arx_transition(src: Path, kind: str) -> dict[str, np.ndarray]:
    arrs = load(src)
    d = regen(kind)
    _, b = split_bounds()
    arrs["learned_A_fw"] = varx_transition(d["y"][:b], d["u"][:b])
    return arrs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["kalman", "window_ridge", "arx_transition"])
    p.add_argument("--dst", required=True)
    p.add_argument("--src", default=None)
    p.add_argument("--method", default="braid")
    a = p.parse_args()
    for sim in SIMS:
        if a.mode == "kalman":
            arrs = kalman_oracle(sim)
        elif a.mode == "window_ridge":
            arrs = window_ridge(sim)
        else:
            src = Path(a.src) / f"{a.method}_{sim}.npz"
            arrs = arx_transition(src, sim)
        if "learned_A_fw" in arrs:
            print(f"[{a.mode}] {sim} eig(true_A)={np.linalg.eigvals(arrs['true_A'])} "
                  f"eig(learned)={np.linalg.eigvals(arrs['learned_A_fw'])}")
        save(Path(a.dst) / f"{a.method}_{sim}.npz", arrs)


if __name__ == "__main__":
    main()
