from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from ultralytics import YOLO

from src.utils.config import load_yaml
from src.utils.io import ensure_dir


def load_class_names(path: Path) -> List[str]:
    data = load_yaml(path)
    names = data.get("names", [])
    if not isinstance(names, list):
        return []
    return names


def to_output_payload(results: Any, class_names: List[str]) -> Dict[str, Any]:
    payload: Dict[str, Any] = {"detections": []}
    if not results or len(results) == 0:
        return payload

    first = results[0]
    if first.boxes is None:
        return payload

    for box in first.boxes:
        cls_id = int(box.cls.item())
        conf = float(box.conf.item())
        xyxy = [int(v) for v in box.xyxy[0].tolist()]
        cls_name = class_names[cls_id] if 0 <= cls_id < len(class_names) else str(cls_id)
        payload["detections"].append(
            {
                "class_id": cls_id,
                "class_name": cls_name,
                "confidence": conf,
                "bbox_xyxy": xyxy,
            }
        )
    return payload


def run_infer(config_path: str, source: str) -> None:
    cfg = load_yaml(config_path)
    infer_cfg = cfg["inference"]
    out_cfg = cfg["output"]

    save_dir = ensure_dir(ROOT / out_cfg["save_dir"])
    class_names = load_class_names(ROOT / infer_cfg["classes_file"])
    model = YOLO(str(ROOT / infer_cfg["weights"]))

    results = model.predict(
        source=source,
        device=infer_cfg["device"],
        imgsz=infer_cfg["imgsz"],
        conf=infer_cfg["conf"],
        iou=infer_cfg["iou"],
        max_det=infer_cfg["max_det"],
        save=out_cfg["save_visualization"],
        project=str(save_dir),
        name="visualization",
        exist_ok=True,
    )

    if out_cfg["save_json"]:
        payload = to_output_payload(results, class_names)
        out_file = save_dir / "detections.json"
        out_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved detection JSON: {out_file}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run YOLO sign detector inference.")
    parser.add_argument(
        "--config", default="configs/infer.yaml", help="Path to infer config."
    )
    parser.add_argument(
        "--source", required=True, help="Image path, video path, camera id or URL."
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_infer(args.config, args.source)
