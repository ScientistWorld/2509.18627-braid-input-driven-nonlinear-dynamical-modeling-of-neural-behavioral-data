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
    args = ap.parse_args()
    {"restarts": restarts, "brute": brute, "shortcuts": shortcuts}[args.cmd](args)


if __name__ == "__main__":
    main()
