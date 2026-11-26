"""Rank proxy (pure Python): sum over experiments of weight * sum over metrics
|coefficient| * improvement over the reference in the metric's better direction.

The real rank also divides each metric's improvement by its spread across the
attempts later ranked on this gym; that spread is unknown here, so this proxy
reports the undivided sum (and summarize.py adds a seed-spread-normalized one).
Missing values are skipped, as the rank does; NaN values are listed separately.

Usage: rank_proxy.py CANDIDATE_scores_test.json REFERENCE_scores_test.json reference.json [method]
"""

from __future__ import annotations

import json
import math
import sys


def load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def proxy(cand, ref, spec, method="braid", scale=None):
    out = {"total": 0.0, "experiments": {}, "missing": [], "nan": []}
    for exp, es in spec["experiments"].items():
        w = es.get("weight", 1.0)
        er = {"contribution": 0.0, "metrics": {}}
        ref_m = ref["experiments"][exp]["results"]["braid"]
        cand_m = None
        if cand is not None:
            cand_m = cand.get("experiments", {}).get(exp, {}).get("results", {}).get(method)
        for m, ms in es["metrics"].items():
            sign = 1.0 if ms["higher_is_better"] else -1.0
            if cand_m is None or m not in cand_m or cand_m[m] is None:
                out["missing"].append(f"{exp}/{m}")
                continue
            v = float(cand_m[m])
            if not math.isfinite(v):
                out["nan"].append(f"{exp}/{m}")
                continue
            d = sign * (v - float(ref_m[m]))
            if scale is not None:
                s = scale.get(exp, {}).get(m)
                d = d / s if s else d
            c = w * abs(ms["coefficient"]) * d
            er["metrics"][m] = {"value": v, "ref": ref_m[m], "improvement": d, "weighted": c}
            er["contribution"] += c
        out["experiments"][exp] = er
        out["total"] += er["contribution"]
    return out


def main():
    cand = load(sys.argv[1])
    ref = load(sys.argv[2])
    spec = load(sys.argv[3])
    method = sys.argv[4] if len(sys.argv) > 4 else "braid"
    print(json.dumps(proxy(cand, ref, spec, method), indent=2, allow_nan=True))


if __name__ == "__main__":
    main()
