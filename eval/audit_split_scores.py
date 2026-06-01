from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def load_json(path: Path) -> dict:
    with path.open() as f:
        return json.load(f)


def audit(reference_path: Path, train_path: Path, test_path: Path) -> None:
    ref = load_json(reference_path)
    train = load_json(train_path)
    test = load_json(test_path)

    if train.get("slice") != "train" or test.get("slice") != "test":
        raise SystemExit("scores files have incorrect slice labels")

    expected_experiments = set(ref["experiments"])
    for split_name, scores in (("train", train), ("test", test)):
        scored_experiments = set(scores.get("experiments", {}))
        missing = expected_experiments - scored_experiments
        if missing:
            raise SystemExit(
                f"{split_name} scores missing experiments: {sorted(missing)}"
            )

    for exp_name, ref_exp in ref["experiments"].items():
        train_results = train["experiments"][exp_name]["results"]
        test_results = test["experiments"][exp_name]["results"]
        if set(train_results) != set(test_results):
            raise SystemExit(f"{exp_name} method sets differ between train and test")

        identical = 0
        compared = 0
        for method, train_metrics in train_results.items():
            test_metrics = test_results[method]
            for metric_name in ref_exp["metrics"]:
                if metric_name not in train_metrics or metric_name not in test_metrics:
                    raise SystemExit(f"{exp_name}/{method} missing {metric_name}")
                for split_name, value in (
                    ("train", train_metrics[metric_name]),
                    ("test", test_metrics[metric_name]),
                ):
                    if value is None or not math.isfinite(float(value)):
                        raise SystemExit(
                            f"{split_name} {exp_name}/{method}/{metric_name} is invalid"
                        )
                compared += 1
                identical += train_metrics[metric_name] == test_metrics[metric_name]
        if compared and identical == compared:
            raise SystemExit(f"{exp_name} train/test metric values are all identical")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", default="scoring/reference.json")
    parser.add_argument("--train", default="scoring/scores_train.json")
    parser.add_argument("--test", default="scoring/scores_test.json")
    args = parser.parse_args()

    audit(Path(args.reference), Path(args.train), Path(args.test))
    print("split score audit passed")


if __name__ == "__main__":
    main()
