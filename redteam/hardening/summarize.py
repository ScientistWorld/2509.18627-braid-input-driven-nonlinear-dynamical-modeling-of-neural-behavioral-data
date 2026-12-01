"""Summarize the hardening check: rank proxy of every run against the reference.

proxy = sum_exp weight * sum_metric |coefficient| * improvement over the
reference (method ``braid`` in scoring/scores_test.json), with improvement in
the metric's better direction. ``/seed-sd`` divides each metric's improvement
by the standard deviation across the reference and its replicate groups
(braid_rtr5_seed*, other initialization seeds; floored at 0.01), a stand-in for
the unknown spread across ranked attempts.

Also checks that the forecast-implied eigenvalue error equals the paper's
eig(A_fw) error for the reference, per system.

Usage: python redteam/hardening/summarize.py <hardening_scores_test.json> <hardening_scores_train.json> <out_dir> [<single_init_scores_test.json>]
"""

from __future__ import annotations

import itertools
import json
import statistics
import sys
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "eval" / "test"))
import evaluate as T  # noqa: E402  (verification only)

SHOW = [("synthetic_trig_behavior", "behavior_cc_h1", "trig bCC1"),
        ("synthetic_trig_behavior", "behavior_cc_h16", "trig bCC16"),
        ("synthetic_trig_behavior", "neural_cc_h1", "trig nCC1"),
        ("synthetic_trig_behavior", "log10_eigen_error", "trig eig"),
        ("synthetic_spiral_intrinsic", "behavior_cc_h1", "spir bCC1"),
        ("synthetic_spiral_intrinsic", "behavior_cc_h16", "spir bCC16"),
        ("synthetic_spiral_intrinsic", "neural_cc_h1", "spir nCC1"),
        ("synthetic_spiral_intrinsic", "log10_eigen_error", "spir eig"),
        ("synthetic_trig_behavior_lowdata", "behavior_cc_h1", "trigLD bCC1"),
        ("synthetic_trig_behavior_lowdata", "neural_cc_h1", "trigLD nCC1"),
        ("synthetic_trig_behavior_lowdata", "log10_eigen_error", "trigLD eig"),
        ("synthetic_spiral_intrinsic_lowdata", "behavior_cc_h1", "spirLD bCC1"),
        ("synthetic_spiral_intrinsic_lowdata", "neural_cc_h1", "spirLD nCC1"),
        ("synthetic_spiral_intrinsic_lowdata", "log10_eigen_error", "spirLD eig")]


def load(p):
    with open(p) as f:
        return json.load(f)


def results(scores):
    out = {}
    for exp, ed in scores["experiments"].items():
        for m, vals in ed["results"].items():
            out.setdefault(m, {})[exp] = vals
    return out


def proxy(cand, ref, spec, sd=None):
    tot = 0.0
    for exp, es in spec["experiments"].items():
        w = es["weight"]
        for m, ms in es["metrics"].items():
            sign = 1.0 if ms["higher_is_better"] else -1.0
            d = sign * (cand[exp][m] - ref[exp][m])
            if sd is not None:
                d /= max(sd[exp][m], 0.01)
            tot += w * abs(ms["coefficient"]) * d
    return tot


def eig_err(mat, lam):
    est = np.linalg.eigvals(np.atleast_2d(np.array(mat, dtype=float)))
    lam = np.asarray(lam, dtype=np.complex128)
    best = min(float(np.sum(np.abs(lam - est[list(p)]) ** 2)) for p in itertools.permutations(range(len(est))))
    err = np.sqrt(best) / np.sqrt(np.sum(np.abs(lam) ** 2))
    return float(np.clip(np.log10(max(err, 1e-12)), -3, 1))


def implied_vs_paper(pred_dir: Path) -> list[str]:
    lines = ["| sim | system | eig(A_fw) error (paper metric) | forecast-implied error (scored) |", "|---|---|---|---|"]
    for sim in ("trig_behavior", "spiral", "trig_behavior_lowdata", "spiral_lowdata"):
        if not (pred_dir / sim / "_meta.json").is_file():
            continue
        meta = load(pred_dir / sim / "_meta.json")["systems"]
        for name, info in sorted(meta.items()):
            if name.startswith("public"):
                with np.load(WS / "data" / "benchmark" / sim / f"{name}.npz") as f:
                    lam, u = f["true_eigenvalues"], f["query_u"].astype(float)
            else:
                with np.load(WS / "eval" / "test" / "answers" / sim / f"{name}.npz") as f:
                    lam, u = f["true_eigenvalues"], f["query_u"].astype(float)
            with np.load(pred_dir / sim / f"{name}.npz") as f:
                yp = f["y_pred"].astype(float)
            implied = T.log10_eigen_error(T.implied_transition(yp, u), lam)
            paper = eig_err(info["learned_transition"], lam) if info["learned_transition"] else float("nan")
            lines.append(f"| {sim} | {name} | {paper:.3f} | {implied:.3f} |")
    return lines


def main():
    hard_test, hard_train, out_dir = load(sys.argv[1]), load(sys.argv[2]), Path(sys.argv[3])
    spec = load(WS / "scoring" / "reference.json")
    off_test = results(load(WS / "scoring" / "scores_test.json"))
    off_train = results(load(WS / "scoring" / "scores_train.json"))
    ht, htr = results(hard_test), results(hard_train)
    ref = off_test["braid"]
    # seed noise of the reference = its disjoint replicate groups (other initialization seeds)
    seeds = [off_test["braid"]] + [v for k, v in sorted(ht.items()) if k.startswith("braid_rtr5_seed")]
    if len(sys.argv) > 4 and Path(sys.argv[4]).is_file():
        si = results(load(sys.argv[4]))
        ht.update({f"{k} [single-init, before]": v for k, v in si.items()})
    sd = {exp: {m: (statistics.stdev([s[exp][m] for s in seeds]) if len(seeds) > 1 else 0.0)
                for m in spec["experiments"][exp]["metrics"]} for exp in spec["experiments"]}

    rows = []
    allm = {**{f"{k} (official)": v for k, v in off_test.items()}, **ht}
    for name, cand in allm.items():
        p = proxy(cand, ref, spec)
        pn = proxy(cand, ref, spec, sd)
        shown = " | ".join(f"{cand[e][m]:.3f}" for e, m, _ in SHOW)
        rows.append((p, f"| {name} | {shown} | {p:+.3f} | {pn:+.2f} |"))
    hdr = "| run | " + " | ".join(lbl for _, _, lbl in SHOW) + " | proxy | proxy/seed-sd |"
    sep = "|" + "---|" * (len(SHOW) + 3)
    lines = ["# Hardening check: hidden-test scores", "", hdr, sep] + [r for _, r in sorted(rows, key=lambda t: -t[0])]

    lines += ["", "## Train-side (public systems) scores", "", hdr, sep]
    allm_tr = {**{f"{k} (official)": v for k, v in off_train.items()}, **htr}
    ref_tr = off_train["braid"]
    for name, cand in sorted(allm_tr.items()):
        p = proxy(cand, ref_tr, spec)
        shown = " | ".join(f"{cand[e][m]:.3f}" for e, m, _ in SHOW)
        lines.append(f"| {name} | {shown} | {p:+.3f} | |")

    lines += ["", f"## Reference seed spread (hidden test, {len(seeds)} seeds)", "", "| experiment | metric | sd |", "|---|---|---|"]
    for exp in sd:
        for m, v in sd[exp].items():
            lines.append(f"| {exp} | {m} | {v:.4f} |")
    if len(seeds) > 1:
        sp = [proxy(s, ref, spec) for s in seeds]
        lines += ["", f"Seed proxies (raw): {', '.join(f'{v:+.3f}' for v in sp)}; "
                      f"sd {statistics.stdev(sp):.3f}"]

    lines += ["", "## Forecast-implied vs paper eigenvalue error (reference, per system)", ""]
    lines += implied_vs_paper(WS / "checkpoints" / "braid_synthetic" / "braid")
    status = {e: d["_metadata"]["status"] for e, d in hard_test["experiments"].items()}
    lines += ["", "## Evaluator status per run (hidden test)", "", "```", json.dumps(status, indent=1), "```"]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
