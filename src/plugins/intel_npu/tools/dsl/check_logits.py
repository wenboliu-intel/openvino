"""Compare all saved DSL logits against independent reference-export outputs."""

import argparse
import json
from pathlib import Path

import numpy as np


def compare(reference, actual):
    results = {}
    for name in ("reference_first", "reference_second", "reference_continuation"):
        expected = np.load(reference / f"{name}.npy", allow_pickle=False).reshape(-1).astype(np.float64)
        observed = np.fromfile(actual / f"{name}.f32", dtype="<f4").astype(np.float64)
        if observed.shape != expected.shape or not expected.size:
            raise ValueError(f"{name}: logits shape mismatch")
        if not np.isfinite(observed).all() or not np.isfinite(expected).all():
            raise ValueError(f"{name}: nonfinite logits")
        expected_norm = float(np.linalg.norm(expected))
        observed_norm = float(np.linalg.norm(observed))
        if min(expected_norm, observed_norm) == 0:
            raise ValueError(f"{name}: zero-norm logits")
        cosine = float(np.dot(expected, observed) / (expected_norm * observed_norm))
        relative_l2 = float(np.linalg.norm(expected - observed) / expected_norm)
        top1_equal = bool(expected.argmax() == observed.argmax())
        results[name] = {"cosine": cosine, "relative_l2": relative_l2, "top1_equal": top1_equal,
                         "max_abs_error": float(np.max(np.abs(expected - observed))),
                         "passed": cosine >= 0.99 and relative_l2 <= 0.1 and top1_equal}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--actual", type=Path, required=True)
    args = parser.parse_args()
    results = compare(args.reference, args.actual)
    print(json.dumps(results, indent=2))
    return 0 if all(result["passed"] for result in results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())