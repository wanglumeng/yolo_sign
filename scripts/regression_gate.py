from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="A/B regression gate for model release.")
    parser.add_argument("--baseline", required=True, help="Baseline eval summary JSON.")
    parser.add_argument("--candidate", required=True, help="Candidate eval summary JSON.")
    parser.add_argument(
        "--max-recall-drop",
        type=float,
        default=0.02,
        help="Allowed recall drop on key classes.",
    )
    parser.add_argument(
        "--min-map50",
        type=float,
        default=0.90,
        help="Minimum candidate mAP@0.5 threshold.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    baseline = load_json(Path(args.baseline))
    candidate = load_json(Path(args.candidate))

    recall_drop = baseline["box_recall"] - candidate["box_recall"]
    map50_pass = candidate["box_map50"] >= args.min_map50
    recall_pass = recall_drop <= args.max_recall_drop
    decision = map50_pass and recall_pass

    print("Regression Gate Result")
    print(f"  baseline_recall: {baseline['box_recall']:.4f}")
    print(f"  candidate_recall: {candidate['box_recall']:.4f}")
    print(f"  recall_drop: {recall_drop:.4f}")
    print(f"  candidate_map50: {candidate['box_map50']:.4f}")
    print(f"  map50_pass: {map50_pass}")
    print(f"  recall_pass: {recall_pass}")
    print(f"  release_decision: {'GO' if decision else 'NO-GO'}")
