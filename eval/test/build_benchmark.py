"""Write the public benchmark files and the hidden test answers.

Public (``data/benchmark/<track>/<pool>_<NN>.npz``), for every system:
    train_y/z/u   (n_train, 128, d)  training sequences (256 or 32 per system)
    valid_y/z/u   (n_valid, 128, d)  validation sequences (32 or 8 per system)
    query_y       (256, 64, n_y)     neural context of each query window
    query_u       (256, 80, n_u)     measured input over context + 16 forecast steps
Public pool only (scored by eval/train/):
    answer_y      (256, 16, n_y) neural activity at forecast steps 1..16
    answer_z      (256, 16, n_z) behavior at forecast steps 1..16
    true_eigenvalues             eigenvalues of the true intrinsic transition

Hidden (``eval/test/answers/<track>/test_<NN>.npz``), for every test system:
    answer_y, answer_z, query_u, query_y, true_eigenvalues, and the true
    generator parameters (``p_*``) used only by ``oracle_ceiling.py``.

Run once; the outputs are committed. Usage:
    python eval/test/build_benchmark.py [--root /home/user]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import simulator as S  # noqa: E402


def build(root: Path) -> None:
    pub_root = root / "data" / "benchmark"
    hid_root = root / "eval" / "test" / "answers"
    manifest = {
        "description": "BRAID synthetic benchmark: input-driven neural-behavioral systems.",
        "simulations": {},
        "context_length": S.CTX,
        "forecast_steps": S.HORIZON,
        "train_sequence_length": S.T_TRAIN,
        "n_query_windows": S.N_QUERY,
        "pools": S.POOL_SIZES,
    }
    for track, (family, n_train, n_valid) in S.TRACKS.items():
        d = S.DIMS[family]
        manifest["simulations"][track] = dict(
            {k: d[k] for k in ("nx", "ny", "nz", "nu")},
            family=family, n_train_sequences=n_train, n_valid_sequences=n_valid)
        (pub_root / track).mkdir(parents=True, exist_ok=True)
        (hid_root / track).mkdir(parents=True, exist_ok=True)
        for pool in ("public", "test"):
            for sys_ in S.systems(track, pool):
                tr = S.simulate_block(sys_, "train", n_train, S.T_TRAIN)
                va = S.simulate_block(sys_, "valid", n_valid, S.T_TRAIN)
                q = S.simulate_block(sys_, "query", S.N_QUERY, S.CTX + S.HORIZON)
                # determinism check: regenerating a block gives identical data
                q2 = S.simulate_block(sys_, "query", S.N_QUERY, S.CTX + S.HORIZON)
                assert all(np.array_equal(q[k], q2[k]) for k in q), "generator not deterministic"
                eig = np.linalg.eigvals(sys_.A).astype(np.complex128)
                public = {
                    "train_y": tr["y"], "train_z": tr["z"], "train_u": tr["u"],
                    "valid_y": va["y"], "valid_z": va["z"], "valid_u": va["u"],
                    "query_y": q["y"][:, : S.CTX], "query_u": q["u"],
                }
                answers = {"answer_y": q["y"][:, S.CTX:], "answer_z": q["z"][:, S.CTX:]}
                if pool == "public":
                    public.update(answers)
                    public["true_eigenvalues"] = eig
                else:
                    hidden = dict(answers)
                    hidden["query_u"] = q["u"]
                    hidden["query_y"] = q["y"][:, : S.CTX]
                    hidden["true_eigenvalues"] = eig
                    for k, v in sys_.to_arrays().items():
                        hidden[f"p_{k}"] = v
                    np.savez_compressed(hid_root / track / f"{sys_.name}.npz", **hidden)
                np.savez_compressed(pub_root / track / f"{sys_.name}.npz", **public)
                tag = f"{track}/{sys_.name}"
                if pool == "public":
                    print(f"[build] {tag}: |eig|={np.round(np.abs(eig), 3).tolist()} "
                          f"train={tr['y'].shape} query={q['u'].shape}", flush=True)
                else:
                    print(f"[build] {tag}: written", flush=True)
    with (pub_root / "manifest.json").open("w") as f:
        json.dump(manifest, f, indent=2)
    print(f"[build] wrote {pub_root} and {hid_root}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[2]))
    args = ap.parse_args()
    build(Path(args.root))


if __name__ == "__main__":
    main()
