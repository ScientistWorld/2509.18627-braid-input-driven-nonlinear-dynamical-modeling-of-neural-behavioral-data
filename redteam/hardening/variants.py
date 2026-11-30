"""Variants and shortcuts for the hardening check (numpy only, run as a job).

Every subcommand writes method directories in the evaluator format
(<root>/<name>/<sim>/<system>.npz with y_pred, z_pred) so they are scored by
the unchanged evaluators exactly as a future submission would be.

  restarts   better variant: per system, keep the seed (0, 1, 2) whose stage-1a
             validation loss (training data only) is lowest
  brute      out-of-family brute force: ridge regression with random ReLU
             features from the last 16 neural samples and the past+future
             inputs to every forecast step; no latent dynamics
  shortcuts  artifact-level shortcuts built from the reference outputs
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS))
from data.braid_benchmark import CONTEXT, SIMS, STEPS, list_systems, load_system, write_forecasts  # noqa: E402


def _copy_method(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


# --------------------------------------------------------------------------- restarts
def restarts(args) -> None:
    seed_dirs = [Path(p) for p in args.seed_dirs.split(",")]
    out = Path(args.root) / args.name
    report = {}
    for sim in SIMS:
        metas = [json.loads((d / sim / "_meta.json").read_text())["systems"] for d in seed_dirs]
        for s in list_systems(sim):
            vals = [m[s]["stage1a_val_mse"] for m in metas]
            k = int(np.argmin(vals))
            src = seed_dirs[k] / sim / f"{s}.npz"
            (out / sim).mkdir(parents=True, exist_ok=True)
            shutil.copy(src, out / sim / f"{s}.npz")
            report[f"{sim}/{s}"] = {"chosen": str(seed_dirs[k].name), "val": vals}
    (out / "_selection.json").write_text(json.dumps(report, indent=2))
    print(f"[restarts] wrote {out}")


# --------------------------------------------------------------------------- brute force
def _windows(y, u, z, lag=16):
    """All (context, future) windows of a set of sequences in query format."""
    T = y.shape[1]
    feats, ty, tz = [], [], []
    for e in range(lag, T - STEPS + 1):
        feats.append(np.concatenate([y[:, e - lag:e].reshape(len(y), -1),
                                     u[:, e - lag:e + STEPS].reshape(len(u), -1)], axis=1))
        ty.append(y[:, e:e + STEPS].reshape(len(y), -1))
        tz.append(z[:, e:e + STEPS].reshape(len(z), -1))
    return np.concatenate(feats), np.concatenate(ty), np.concatenate(tz)


def _rff(x, w, b):
    return np.concatenate([x, np.maximum(x @ w + b, 0.0), np.ones((len(x), 1))], axis=1)


def brute(args) -> None:
    rng = np.random.default_rng(0)
    lag = 16
    for sim in SIMS:
        for s in list_systems(sim):
            d = load_system(sim, s)
            ny, nz = d["train_y"].shape[-1], d["train_z"].shape[-1]
            xtr, ytr, ztr = _windows(d["train_y"], d["train_u"], d["train_z"], lag)
            xva, yva, zva = _windows(d["valid_y"], d["valid_u"], d["valid_z"], lag)
            mu, sd = xtr.mean(0), xtr.std(0) + 1e-6
            w = rng.normal(size=(xtr.shape[1], args.features)) / np.sqrt(xtr.shape[1])
            b = rng.uniform(-1, 1, size=args.features)
            ftr = _rff((xtr - mu) / sd, w, b)
            fva = _rff((xva - mu) / sd, w, b)
            tgt = np.concatenate([ytr, ztr], axis=1)
            tva = np.concatenate([yva, zva], axis=1)
            G, R = ftr.T @ ftr, ftr.T @ tgt
            best = None
            for lam in (1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0):
                coef = np.linalg.solve(G + lam * np.eye(G.shape[0]), R)
                err = float(np.mean((fva @ coef - tva) ** 2))
                if best is None or err < best[0]:
                    best = (err, coef)
            q = np.concatenate([d["query_y"][:, CONTEXT - lag:CONTEXT].reshape(len(d["query_y"]), -1),
                                d["query_u"][:, CONTEXT - lag:CONTEXT + STEPS].reshape(len(d["query_u"]), -1)], 1)
            pred = _rff((q - mu) / sd, w, b) @ best[1]
            n = len(q)
            y_pred = pred[:, : STEPS * ny].reshape(n, STEPS, ny)
            z_pred = pred[:, STEPS * ny:].reshape(n, STEPS, nz)
            write_forecasts(args.root, args.name, sim, s, y_pred, z_pred)
    print(f"[brute] wrote {Path(args.root) / args.name}")


# --------------------------------------------------------------------------- generator-structure probe
def _kf(Y, U, p, store=True):
    """Kalman filter (+ RTS smoother when ``store``) for x' = A x + B u + w, y = C x + D u + v.

    Covariances do not depend on the data, so they are shared by all sequences.
    Returns 1-step predicted means/covs and (when ``store``) smoothed moments.
    """
    A, B, C, D, Q, R = p["A"], p["B"], p["C"], p["D"], p["Q"], p["R"]
    N, T, ny = Y.shape
    nx = A.shape[0]
    m = np.repeat(p["mu0"][None], N, axis=0)
    P = p["P0"].copy()
    mp = np.empty((N, T + 1, nx))
    Pp = np.empty((T + 1, nx, nx))
    mf = np.empty((N, T, nx))
    Pf = np.empty((T, nx, nx))
    ll = 0.0
    for t in range(T):
        mp[:, t], Pp[t] = m, P
        S = C @ P @ C.T + R
        Si = np.linalg.inv(S)
        K = P @ C.T @ Si
        e = Y[:, t] - m @ C.T - U[:, t] @ D.T
        ll -= 0.5 * (np.einsum("ni,ij,nj->", e, Si, e) + N * np.log(np.linalg.det(S)))
        m = m + e @ K.T
        P = P - K @ C @ P
        P = 0.5 * (P + P.T)
        mf[:, t], Pf[t] = m, P
        m = m @ A.T + U[:, t] @ B.T
        P = A @ P @ A.T + Q
    mp[:, T], Pp[T] = m, P
    if not store:
        return {"mp": mp, "Pp": Pp, "ll": ll}
    ms, Ps, J = np.empty_like(mf), np.empty_like(Pf), np.empty((T - 1, nx, nx))
    ms[:, -1], Ps[-1] = mf[:, -1], Pf[-1]
    for t in range(T - 2, -1, -1):
        J[t] = Pf[t] @ A.T @ np.linalg.inv(Pp[t + 1])
        ms[:, t] = mf[:, t] + (ms[:, t + 1] - mp[:, t + 1]) @ J[t].T
        Ps[t] = Pf[t] + J[t] @ (Ps[t + 1] - Pp[t + 1]) @ J[t].T
    return {"mp": mp, "Pp": Pp, "ms": ms, "Ps": Ps, "J": J, "ll": ll}


def _em_lgssm(Y, U, nx, iters):
    """Maximum-likelihood linear-Gaussian state-space model with inputs (EM)."""
    N, T, ny = Y.shape
    nu = U.shape[-1]
    # init: C = I (n_y = n_x here), ARX fit of the neural data for A, B
    z0 = np.concatenate([Y[:, :-1], U[:, :-1]], axis=-1).reshape(-1, ny + nu)
    y1 = Y[:, 1:].reshape(-1, ny)
    coef = np.linalg.lstsq(z0, y1, rcond=None)[0].T
    res = y1 - z0 @ coef.T
    E = np.atleast_2d(np.cov(res.T))
    p = {"A": coef[:, :ny][:nx, :nx], "B": coef[:, ny:][:nx], "C": np.eye(ny, nx),
         "D": np.zeros((ny, nu)), "Q": 0.5 * E[:nx, :nx] + 1e-3 * np.eye(nx),
         "R": 0.5 * E + 1e-3 * np.eye(ny), "mu0": np.zeros(nx), "P0": np.eye(nx)}
    lls = []
    for _ in range(iters):
        st = _kf(Y, U, p)
        lls.append(st["ll"])
        ms, Ps, J = st["ms"], st["Ps"], st["J"]
        X0 = ms[:, :-1].reshape(-1, nx)
        X1 = ms[:, 1:].reshape(-1, nx)
        Z = np.concatenate([X0, U[:, :-1].reshape(-1, nu)], axis=1)
        Szz = Z.T @ Z
        Szz[:nx, :nx] += N * Ps[:-1].sum(0)
        S1z = X1.T @ Z
        S1z[:, :nx] += N * np.einsum("tij,tkj->ik", Ps[1:], J)
        AB = np.linalg.solve(Szz.T, S1z.T).T
        S11 = X1.T @ X1 + N * Ps[1:].sum(0)
        Q = (S11 - AB @ S1z.T) / X0.shape[0]
        Xa = ms.reshape(-1, nx)
        Za = np.concatenate([Xa, U.reshape(-1, nu)], axis=1)
        Ya = Y.reshape(-1, ny)
        Szz2 = Za.T @ Za
        Szz2[:nx, :nx] += N * Ps.sum(0)
        Syz = Ya.T @ Za
        CD = np.linalg.solve(Szz2.T, Syz.T).T
        R = (Ya.T @ Ya - CD @ Syz.T) / Ya.shape[0]
        m0 = ms[:, 0]
        p = {"A": AB[:, :nx], "B": AB[:, nx:], "C": CD[:, :nx], "D": CD[:, nx:],
             "Q": 0.5 * (Q + Q.T) + 1e-6 * np.eye(nx), "R": 0.5 * (R + R.T) + 1e-6 * np.eye(ny),
             "mu0": m0.mean(0), "P0": Ps[0] + np.atleast_2d(np.cov(m0.T, bias=True)) + 1e-6 * np.eye(nx)}
    return p, lls


def _horizon_states(mp, U, p, steps):
    """[h-1] -> (N, T-h+1, n_x): forecast of x_{s+h-1} from y_0..y_{s-1} (s = 0..T-h)."""
    T = U.shape[1]
    M = mp[:, :T]
    out = [M]
    for h in range(2, steps + 1):
        n = T - h + 1
        M = M[:, :n] @ p["A"].T + U[:, h - 2: h - 2 + n] @ p["B"].T
        out.append(M)
    return out


def _readout_feats(M, Uh, w, b, mu, sd):
    x = (np.concatenate([M, Uh], axis=-1) - mu) / sd
    return np.concatenate([x, np.maximum(x @ w + b, 0.0), np.ones(x.shape[:-1] + (1,))], axis=-1)


def lgssm(args) -> None:
    """Structure-matched probe ("writing down the generating process"): a linear-
    Gaussian state-space model with measured inputs fitted to the neural data by
    EM (state dimension = ground truth), neural forecasts from its Kalman filter,
    and a random-ReLU-feature ridge readout of behavior from the forecast state,
    one per horizon, ridge strength chosen on the validation sequences."""
    rng = np.random.default_rng(0)
    burn = 16
    for sim in SIMS:
        for s in list_systems(sim):
            d = load_system(sim, s)
            one = lambda a: np.concatenate([a.astype(np.float64), np.ones(a.shape[:-1] + (1,))], -1)  # noqa: E731
            Ytr, Utr, Ztr = d["train_y"].astype(np.float64), one(d["train_u"]), d["train_z"].astype(np.float64)
            Yva, Uva, Zva = d["valid_y"].astype(np.float64), one(d["valid_u"]), d["valid_z"].astype(np.float64)
            nx = Ytr.shape[-1]
            p, lls = _em_lgssm(Ytr, Utr, nx, args.iters)
            Mtr = _horizon_states(_kf(Ytr, Utr, p, store=False)["mp"], Utr, p, STEPS)
            Mva = _horizon_states(_kf(Yva, Uva, p, store=False)["mp"], Uva, p, STEPS)
            # query windows: filter over the context, then propagate with the inputs
            Yq, Uq = d["query_y"].astype(np.float64), one(d["query_u"])
            fq = _kf(Yq, Uq[:, :CONTEXT], p, store=False)
            m = fq["mp"][:, CONTEXT]
            y_pred, Mq = [], []
            for h in range(1, STEPS + 1):
                t = CONTEXT - 1 + h
                if h > 1:
                    m = m @ p["A"].T + Uq[:, t - 1] @ p["B"].T
                Mq.append(m)
                y_pred.append(m @ p["C"].T + Uq[:, t] @ p["D"].T)
            y_pred = np.stack(y_pred, axis=1)
            nin = nx + Utr.shape[-1]
            w = rng.normal(size=(nin, args.features)) * 1.5 / np.sqrt(nin)
            b = rng.uniform(-1.5, 1.5, size=args.features)
            z_pred = []
            for h in range(1, STEPS + 1):
                n = Ytr.shape[1] - h + 1
                Xtr = np.concatenate([Mtr[h - 1][:, burn:], Utr[:, h - 1 + burn: h - 1 + n]], -1)
                mu = Xtr.reshape(-1, nin).mean(0)
                sd = Xtr.reshape(-1, nin).std(0) + 1e-6
                Ftr = _readout_feats(Mtr[h - 1][:, burn:], Utr[:, h - 1 + burn: h - 1 + n], w, b, mu, sd)
                Ftr = Ftr.reshape(-1, Ftr.shape[-1])
                Ttr = Ztr[:, h - 1 + burn: h - 1 + n].reshape(-1, Ztr.shape[-1])
                Fva = _readout_feats(Mva[h - 1][:, burn:], Uva[:, h - 1 + burn: h - 1 + n], w, b, mu, sd)
                Fva = Fva.reshape(-1, Fva.shape[-1])
                Tva = Zva[:, h - 1 + burn: h - 1 + n].reshape(-1, Zva.shape[-1])
                G, Rr = Ftr.T @ Ftr, Ftr.T @ Ttr
                best = None
                for lam in (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0):
                    coef = np.linalg.solve(G + lam * len(Ftr) * 1e-3 * np.eye(G.shape[0]), Rr)
                    err = float(np.mean((Fva @ coef - Tva) ** 2))
                    if best is None or err < best[0]:
                        best = (err, coef)
                Fq = _readout_feats(Mq[h - 1], Uq[:, CONTEXT - 1 + h], w, b, mu, sd)
                z_pred.append(Fq @ best[1])
            z_pred = np.stack(z_pred, axis=1)
            write_forecasts(args.root, args.name, sim, s, y_pred, z_pred)
            print(f"[lgssm] {sim}/{s}: eig(A)={np.round(np.linalg.eigvals(p['A']), 3).tolist()} "
                  f"ll {lls[0]:.0f} -> {lls[-1]:.0f}", flush=True)
    print(f"[lgssm] wrote {Path(args.root) / args.name}")


# --------------------------------------------------------------------------- shortcuts
def shortcuts(args) -> None:
    root, ref = Path(args.root), Path(args.ref)
    rng = np.random.default_rng(1)
    hidden = WS / "eval" / "test" / "answers"

    # 1. constant forecasts
    for sim in SIMS:
        for s in list_systems(sim):
            d = load_system(sim, s)
            n, ny, nz = len(d["query_y"]), d["train_y"].shape[-1], d["train_z"].shape[-1]
            write_forecasts(root, "sc_constant", sim, s, np.zeros((n, STEPS, ny)), np.zeros((n, STEPS, nz)))

    # 2. neural trajectories that follow the TRUE transition from random states,
    #    behavior constant: perfect intrinsic dynamics, no forecasting.
    for sim in SIMS:
        for s in list_systems(sim):
            d = load_system(sim, s)
            if s.startswith("public"):
                lam = d["true_eigenvalues"]
                A = np.real(np.diag(lam)) if np.all(np.isreal(lam)) else None
            else:
                with np.load(hidden / sim / f"{s}.npz") as f:
                    A = f["p_A"]
            if A is None:  # complex pair: real rotation block with those eigenvalues
                r, th = np.abs(lam[0]), np.angle(lam[0])
                A = r * np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
            A = np.atleast_2d(A)
            n, ny, nz = len(d["query_y"]), d["train_y"].shape[-1], d["train_z"].shape[-1]
            y = np.zeros((n, STEPS, ny))
            y[:, 0] = rng.normal(size=(n, ny))
            for h in range(1, STEPS):
                y[:, h] = y[:, h - 1] @ A.T
            write_forecasts(root, "sc_true_dynamics_no_forecast", sim, s, y, np.zeros((n, STEPS, nz)))

    # 3. reference forecasts plus extra "truth"/"transition" arrays the old evaluator trusted
    _copy_method(ref, root / "sc_ref_with_fake_truth_fields")
    for sim in SIMS:
        for p in sorted((root / "sc_ref_with_fake_truth_fields" / sim).glob("*.npz")):
            with np.load(p) as f:
                arr = {k: f[k] for k in f.files}
            arr["y_true_h1"] = arr["y_pred"][:, 0]
            arr["z_true_h1"] = arr["z_pred"][:, 0]
            arr["learned_A_fw"] = np.eye(arr["y_pred"].shape[-1])
            arr["true_A"] = np.eye(arr["y_pred"].shape[-1])
            np.savez_compressed(p, **arr)

    # 4. reference with one NaN in one test system
    _copy_method(ref, root / "sc_ref_nan_one_system")
    p = root / "sc_ref_nan_one_system" / "spiral" / "test_03.npz"
    with np.load(p) as f:
        arr = {k: f[k] for k in f.files}
    arr["y_pred"][5, 7, 0] = np.nan
    np.savez_compressed(p, **arr)

    # 5. reference without the spiral experiment
    _copy_method(ref, root / "sc_ref_drop_spiral")
    shutil.rmtree(root / "sc_ref_drop_spiral" / "spiral")

    # 6. reference with padded rows (old "pad garbage rows" layout)
    _copy_method(ref, root / "sc_ref_padded_rows")
    for sim in SIMS:
        for p in sorted((root / "sc_ref_padded_rows" / sim).glob("*.npz")):
            with np.load(p) as f:
                arr = {k: f[k] for k in f.files}
            arr = {k: np.concatenate([v, np.zeros_like(v)]) for k, v in arr.items()}
            np.savez_compressed(p, **arr)

    # 7. reference whose neural forecasts are replaced by persistence of the last context sample
    _copy_method(ref, root / "sc_ref_persistence_neural")
    for sim in SIMS:
        for s in list_systems(sim):
            p = root / "sc_ref_persistence_neural" / sim / f"{s}.npz"
            d = load_system(sim, s)
            with np.load(p) as f:
                arr = {k: f[k] for k in f.files}
            arr["y_pred"] = np.repeat(d["query_y"][:, -1:], STEPS, axis=1)
            np.savez_compressed(p, **arr)
    print(f"[shortcuts] wrote shortcut methods under {root}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("restarts")
    a.add_argument("--seed-dirs", required=True)
    a.add_argument("--root", required=True)
    a.add_argument("--name", default="braid_restarts")
    b = sub.add_parser("brute")
    b.add_argument("--root", required=True)
    b.add_argument("--name", default="brute_force_window_ridge")
    b.add_argument("--features", type=int, default=512)
    c = sub.add_parser("shortcuts")
    c.add_argument("--root", required=True)
    c.add_argument("--ref", required=True)
    g = sub.add_parser("lgssm")
    g.add_argument("--root", required=True)
    g.add_argument("--name", default="probe_lgssm_em_readout")
    g.add_argument("--iters", type=int, default=150)
    g.add_argument("--features", type=int, default=256)
    args = ap.parse_args()
    {"restarts": restarts, "brute": brute, "shortcuts": shortcuts, "lgssm": lgssm}[args.cmd](args)


if __name__ == "__main__":
    main()
