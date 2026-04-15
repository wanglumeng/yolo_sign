from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import List, Tuple


def collect_image_label_pairs(images_dir: Path, labels_dir: Path) -> List[Tuple[Path, Path]]:
    image_exts = {".jpg", ".jpeg", ".png", ".bmp"}
    pairs: List[Tuple[Path, Path]] = []
    for img_path in images_dir.rglob("*"):
        if img_path.suffix.lower() not in image_exts:
            continue
        rel = img_path.relative_to(images_dir)
        label_path = labels_dir / rel.with_suffix(".txt")
        if label_path.exists():
            pairs.append((img_path, label_path))
    return pairs


def split_pairs(
    pairs: List[Tuple[Path, Path]], ratio: Tuple[int, int, int], seed: int
) -> Tuple[List[Tuple[Path, Path]], List[Tuple[Path, Path]], List[Tuple[Path, Path]]]:
    random.seed(seed)
    random.shuffle(pairs)
    total = len(pairs)
    r_sum = sum(ratio)
    n_train = total * ratio[0] // r_sum
    n_val = total * ratio[1] // r_sum
    train_pairs = pairs[:n_train]
    val_pairs = pairs[n_train : n_train + n_val]
    test_pairs = pairs[n_train + n_val :]
    return train_pairs, val_pairs, test_pairs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare YOLO split from raw image/label pairs.")
    parser.add_argument("--images", required=True, help="Raw image root directory.")
    parser.add_argument("--labels", required=True, help="Raw label root directory.")
    parser.add_argument("--ratio", default="8,1,1", help="Split ratio train,val,test.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    ratio = tuple(int(v) for v in args.ratio.split(","))
    pairs = collect_image_label_pairs(Path(args.images), Path(args.labels))
    train_pairs, val_pairs, test_pairs = split_pairs(pairs, ratio, args.seed)
    print(f"Total pairs: {len(pairs)}")
    print(f"Train: {len(train_pairs)}, Val: {len(val_pairs)}, Test: {len(test_pairs)}")
