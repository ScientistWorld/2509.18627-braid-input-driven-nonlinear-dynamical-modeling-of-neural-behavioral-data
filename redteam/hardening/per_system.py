"""Dump per-system hidden-test metrics of every method under the given roots.

Analysis aid for HARDENING.md (paired comparisons across the 10 hidden test
systems); never ranked. Uses the hidden-test metric code unchanged.

Usage: python redteam/hardening/per_system.py <out.json> <pred_root> [<pred_root> ...]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "eval" / "test"))
import evaluate as T  # noqa: E402


def main() -> None:
    out_path, roots = Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]]
    out: dict = {}
    for sim, exp in T.EXPERIMENTS.items():
        systems = T.load_systems(sim)
        for root in roots:
            for mdir in T.discover_methods(root):
                rows = {}
                for sys_ in systems:
                    n, ny = sys_["answer_y"].shape[0], sys_["answer_y"].shape[-1]
                    nz = sys_["answer_z"].shape[-1]
                    pred, err = T.load_prediction(mdir / sim / f"{sys_['name']}.npz", n, ny, nz)
                    if err is None:
                        rows[sys_["name"]] = T.system_metrics(pred[0], pred[1], sys_)
                out.setdefault(mdir.name, {})[exp] = rows
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1, sort_keys=True))
    print(f"[per_system] wrote {out_path} ({len(out)} methods)")


if __name__ == "__main__":
    main()
