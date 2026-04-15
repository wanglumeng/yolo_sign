from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict


def inspect_label_file(label_path: Path, class_count: int) -> Dict[str, int]:
    stats = {
        "empty": 0,
        "invalid_lines": 0,
        "invalid_class_id": 0,
        "out_of_bound": 0,
        "duplicate_rows": 0,
    }
    content = label_path.read_text(encoding="utf-8").strip().splitlines()
    if not content:
        stats["empty"] += 1
        return stats

    seen = set()
    for line in content:
        if line in seen:
            stats["duplicate_rows"] += 1
        seen.add(line)
        parts = line.strip().split()
        if len(parts) != 5:
            stats["invalid_lines"] += 1
            continue
        try:
            cls_id = int(parts[0])
            x, y, w, h = map(float, parts[1:])
        except ValueError:
            stats["invalid_lines"] += 1
            continue
        if cls_id < 0 or cls_id >= class_count:
            stats["invalid_class_id"] += 1
        if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
            stats["out_of_bound"] += 1
    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate YOLO label quality.")
    parser.add_argument("--labels", required=True, help="Root labels directory.")
    parser.add_argument("--class-count", required=True, type=int, help="Number of classes.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    root = Path(args.labels)
    agg = {
        "files": 0,
        "empty": 0,
        "invalid_lines": 0,
        "invalid_class_id": 0,
        "out_of_bound": 0,
        "duplicate_rows": 0,
    }
    for label_path in root.rglob("*.txt"):
        agg["files"] += 1
        stats = inspect_label_file(label_path, args.class_count)
        for k, v in stats.items():
            agg[k] += v

    print("Data quality summary:")
    for k, v in agg.items():
        print(f"  {k}: {v}")
