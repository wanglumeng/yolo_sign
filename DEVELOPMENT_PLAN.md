# Development Plan

## Phase 1: Scaffold and Baseline Config (Week 1)

- Build directory scaffold and executable entry scripts.
- Freeze config templates in `configs/train.yaml`, `configs/eval.yaml`, `configs/infer.yaml`.
- Define model naming and artifact storage conventions.
- Deliverables:
  - runnable project skeleton
  - baseline configs
  - startup guide in `README.md`

## Phase 2: Data Engineering and Quality (Week 1-2)

- Implement data split and leakage prevention.
- Validate labels and image-label consistency.
- Generate data health report and class balance summary.
- Deliverables:
  - `scripts/data_prepare.py`
  - `scripts/data_quality.py`
  - validated `data/classes.yaml`

## Phase 3: Baseline Training (Week 2-3)

- Run baseline model training with reproducible seeds.
- Execute small hyperparameter sweeps.
- Save model artifacts and configuration snapshots.
- Deliverables:
  - `models/weights/best.pt`
  - `models/weights/last.pt`
  - training report under `reports/metrics/`

## Phase 4: Evaluation and Error Analysis (Week 3-4)

- Produce standard metrics and per-class AP.
- Export error cases for small object, night, and occlusion scenarios.
- Produce optimization backlog.
- Deliverables:
  - evaluation report
  - confusion matrix
  - curated false-positive/false-negative samples

## Phase 5: Export and Real-time Inference (Week 4-5)

- Export ONNX and verify parity against PyTorch output.
- Build unified inference entry for image/video/camera.
- Benchmark latency and throughput.
- Deliverables:
  - ONNX model under `models/exports/`
  - inference pipeline in `src/infer.py`
  - performance report

## Phase 6: Regression Gate and Release (Week 5-6)

- Compare candidate model against previous stable baseline.
- Enforce quality gates for accuracy, latency, and stability.
- Finalize release note and rollback instructions.
- Deliverables:
  - `scripts/regression_gate.py` report
  - release checklist
  - go/no-go conclusion
