from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from ultralytics import YOLO

from src.utils.config import dump_yaml, load_yaml
from src.utils.io import ensure_dir


def build_dataset_yaml(cfg: dict) -> Path:
    dataset = cfg["dataset"]
    classes = load_yaml(dataset["classes_file"]).get("names", [])
    data_yaml = {
        "path": str(ROOT),
        "train": dataset["train_images"],
        "val": dataset["val_images"],
        "test": dataset["test_images"],
        "names": {i: name for i, name in enumerate(classes)},
    }
    out_path = ROOT / dataset["cache_file"]
    dump_yaml(data_yaml, out_path)
    return out_path


def run_training(config_path: str) -> None:
    cfg = load_yaml(config_path)
    train_cfg = cfg["model"]
    aug_cfg = cfg.get("augmentation", {})
    artifacts = cfg.get("artifacts", {})
    ensure_dir(ROOT / artifacts.get("weights_dir", "models/weights"))
    ensure_dir(ROOT / artifacts.get("metrics_dir", "reports/metrics"))

    data_yaml = build_dataset_yaml(cfg)
    model = YOLO(train_cfg["pretrained"])
    model.train(
        data=str(data_yaml),
        imgsz=train_cfg["imgsz"],
        batch=train_cfg["batch"],
        epochs=train_cfg["epochs"],
        optimizer=train_cfg["optimizer"],
        lr0=train_cfg["lr0"],
        weight_decay=train_cfg["weight_decay"],
        patience=train_cfg["patience"],
        workers=train_cfg["workers"],
        seed=train_cfg["seed"],
        device=train_cfg["device"],
        amp=train_cfg["amp"],
        project=cfg["project"]["output_root"],
        name=cfg["project"]["name"],
        **aug_cfg,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLO sign detector.")
    parser.add_argument(
        "--config", default="configs/train.yaml", help="Path to train config."
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_training(args.config)
