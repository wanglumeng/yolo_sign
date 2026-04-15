from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from ultralytics import YOLO

from src.utils.config import load_yaml
from src.utils.io import ensure_dir, write_json


def run_eval(config_path: str) -> None:
    cfg = load_yaml(config_path)
    eval_cfg = cfg["evaluation"]
    out_cfg = cfg["outputs"]

    metrics_dir = ensure_dir(ROOT / out_cfg["metrics_dir"])
    ensure_dir(ROOT / out_cfg["error_cases_dir"])

    model = YOLO(str(ROOT / eval_cfg["weights"]))
    results = model.val(
        data=str(ROOT / eval_cfg["data_yaml"]),
        split=eval_cfg["split"],
        imgsz=eval_cfg["imgsz"],
        batch=eval_cfg["batch"],
        device=eval_cfg["device"],
        conf=eval_cfg["conf"],
        iou=eval_cfg["iou"],
        max_det=eval_cfg["max_det"],
        save_json=eval_cfg["save_json"],
    )

    summary = {
        "weights": eval_cfg["weights"],
        "split": eval_cfg["split"],
        "box_map50": float(results.box.map50),
        "box_map": float(results.box.map),
        "box_precision": float(results.box.mp),
        "box_recall": float(results.box.mr),
        "class_names": results.names,
    }
    write_json(summary, metrics_dir / out_cfg["summary_name"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate YOLO sign detector.")
    parser.add_argument(
        "--config", default="configs/eval.yaml", help="Path to eval config."
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_eval(args.config)
