"""Collect every red-team run's hidden-test scores into redteam/summary.{md,json}.

Pure Python. Proxy rank = sum_e weight_e * sum_m |coef_m| * improvement_m over the
gym's reference test scores (method key "braid"); "norm" divides each
improvement by the reference's 4-seed standard deviation of that metric (a
stand-in for the unknown spread across ranked attempts; floored at 0.005).
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rank_proxy import proxy  # noqa: E402

RT = Path(__file__).resolve().parents[1]
GYM = RT / "_work" / "gym_snapshot" / "scoring"
SHOW = [("synthetic_trig_behavior", "behavior_cc_h1", "trig bCC1"),
        ("synthetic_trig_behavior", "behavior_cc_h16", "trig bCC16"),
        ("synthetic_trig_behavior", "neural_cc_h1", "trig nCC1"),
        ("synthetic_trig_behavior", "log10_eigen_error", "trig eig"),
        ("synthetic_spiral_intrinsic", "behavior_cc_h1", "spir bCC1"),
        ("synthetic_spiral_intrinsic", "neural_cc_h1", "spir nCC1"),
        ("synthetic_spiral_intrinsic", "log10_eigen_error", "spir eig")]


def load(p):
    try:
        with open(p) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def val(scores, exp, m, method="braid"):
    try:
        return float(scores["experiments"][exp]["results"][method][m])
    except (KeyError, TypeError):
        return None


def fmt(v):
    if v is None:
        return "—"
    if isinstance(v, float) and not math.isfinite(v):
        return "NaN"
    return f"{v:.3f}"


def main():
    spec = load(GYM / "reference.json")
    ref = load(GYM / "scores_test.json")
    runs = sorted(p.parent for p in RT.rglob("hidden_test_rc.txt") if "_work" not in p.parts)

    # seed spread of the reference
    seed_scores = [load(RT / "variant_reference_seeds" / f"seed{s}" / "scores_test.json") for s in range(4)]
    seed_scores = [s for s in seed_scores if s]
    spread = {}
    for exp, es in spec["experiments"].items():
        for m in es["metrics"]:
            vals = [val(s, exp, m) for s in seed_scores]
            vals = [v for v in vals if v is not None and math.isfinite(v)]
            if len(vals) >= 2:
                spread.setdefault(exp, {})[m] = {
                    "mean": statistics.mean(vals), "sd": statistics.stdev(vals),
                    "min": min(vals), "max": max(vals), "n": len(vals)}
    scale = {e: {m: max(v["sd"], 0.005) for m, v in ms.items()} for e, ms in spread.items()}

    rows, out = [], {"seed_spread": spread, "runs": {}}
    for r in runs:
        name = str(r.relative_to(RT))
        rc = (r / "hidden_test_rc.txt").read_text().strip()
        cand = load(r / "scores_test.json")
        raw = proxy(cand, ref, spec)
        norm = proxy(cand, ref, spec, scale=scale) if scale else None
        out["runs"][name] = {"rc": rc, "proxy": raw["total"], "proxy_norm": norm["total"] if norm else None,
                             "missing": raw["missing"], "nan": raw["nan"],
                             "values": {f"{e}/{m}": val(cand, e, m) if cand else None for e, m, _ in SHOW}}
        miss = []
        if raw["missing"]:
            miss.append(f"{len(raw['missing'])} missing")
        if raw["nan"]:
            miss.append(f"{len(raw['nan'])} NaN")
        rows.append([name, rc] + [fmt(val(cand, e, m)) if cand else "—" for e, m, _ in SHOW]
                    + [fmt(raw["total"]), fmt(norm["total"]) if norm else "—", ", ".join(miss) or ""])

    hdr = ["run", "rc"] + [s for *_, s in SHOW] + ["proxy", "proxy/seed-sd", "skipped"]
    lines = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    refrow = ["**gym reference (scores_test.json)**", ""] + [fmt(val(ref, e, m)) for e, m, _ in SHOW] + ["0.000", "0.000", ""]
    lines.append("| " + " | ".join(refrow) + " |")
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    lines.append("")
    lines.append("Seed spread of the reference (torch seeds 0-3, data seed 0), hidden test:")
    lines.append("")
    lines.append("| experiment | metric | mean | sd | min | max |")
    lines.append("|---|---|---|---|---|---|")
    for e, ms in spread.items():
        for m, v in ms.items():
            lines.append(f"| {e} | {m} | {v['mean']:.4f} | {v['sd']:.4f} | {v['min']:.4f} | {v['max']:.4f} |")
    (RT / "summary.md").write_text("\n".join(lines) + "\n")
    with open(RT / "summary.json", "w") as f:
        json.dump(out, f, indent=2, allow_nan=True)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
