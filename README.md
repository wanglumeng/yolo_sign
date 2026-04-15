# YOLO Sign Detection Project

This repository implements an end-to-end traffic sign detection pipeline based on YOLO, following `spec.md`.

## Project Layout

- `data/`: dataset and class definitions
- `configs/`: train/eval/infer configurations
- `src/`: executable pipeline scripts
- `scripts/`: data quality and regression gate tooling
- `reports/`: metrics and error-case outputs
- `models/`: training artifacts and exported inference models

## Quick Start

1. Install dependencies:
   - `pip install ultralytics pyyaml opencv-python onnxruntime`
2. Prepare data in YOLO format:
   - images under `data/images/{train,val,test}`
   - labels under `data/labels/{train,val,test}`
3. Update class names in `data/classes.yaml`.
4. Run:
   - Train: `python src/train.py --config configs/train.yaml`
   - Eval: `python src/eval.py --config configs/eval.yaml`
   - Infer: `python src/infer.py --config configs/infer.yaml --source demo.mp4`

## Engineering Plan Deliverables

- Architecture and flow: `ARCHITECTURE.md`
- Phase execution plan: `DEVELOPMENT_PLAN.md`
- Subagent task split: `SUBAGENT_PLAYBOOK.md`
- Milestones and quality gates: `MILESTONES.md`
- Risk strategy: `RISK_REGISTER.md`
