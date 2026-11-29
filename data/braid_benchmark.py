"""Loader for the public BRAID synthetic benchmark files in ``data/benchmark/``.

Four datasets (``SIMS``), each with several independent random systems:
``trig_behavior`` and ``spiral`` (256 training + 32 validation sequences per
system) and ``trig_behavior_lowdata`` and ``spiral_lowdata`` (other systems of
the same two kinds, with only 32 training + 8 validation sequences each).
``public_NN`` systems publish the answers of their query windows and the true
intrinsic eigenvalues (they are what ``scripts/evaluate_train.sh`` scores);
``test_NN`` systems publish the same inputs but no answers (they are what the
hidden test scores). For every system:

    train_y/z/u  (n_train, 128, d)  training sequences (neural, behavior, input)
    valid_y/z/u  (n_valid, 128, d)  validation sequences
    query_y      (256, 64, n_y)  neural context of each query window
    query_u      (256, 80, n_u)  measured input over the context and 16 steps after it

A method must write, for every simulation and system,
``<pred_root>/<method>/<sim>/<system>.npz`` with ``y_pred`` (256, 16, n_y) and
``z_pred`` (256, 16, n_z): forecasts of neural activity and behavior at steps
1..16 after the context, using the context neural data and the inputs only.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

BENCH = Path(__file__).resolve().parent / "benchmark"
SIMS = ("trig_behavior", "spiral", "trig_behavior_lowdata", "spiral_lowdata")
CONTEXT = 64
STEPS = 16


def manifest() -> dict:
    with (BENCH / "manifest.json").open() as f:
        return json.load(f)


def list_systems(sim: str, pools: tuple[str, ...] = ("public", "test")) -> list[str]:
    names = []
    for pool in pools:
        names += sorted(p.stem for p in (BENCH / sim).glob(f"{pool}_*.npz"))
    if not names:
        raise FileNotFoundError(f"no benchmark files for {sim} under {BENCH}")
    return names


def load_system(sim: str, name: str) -> dict[str, np.ndarray]:
    with np.load(BENCH / sim / f"{name}.npz", allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def write_forecasts(pred_root: str | Path, method: str, sim: str, name: str,
                    y_pred: np.ndarray, z_pred: np.ndarray) -> Path:
    out = Path(pred_root) / method / sim / f"{name}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, y_pred=np.asarray(y_pred, dtype=np.float32),
                        z_pred=np.asarray(z_pred, dtype=np.float32))
    return out
