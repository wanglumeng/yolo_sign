# Subagent Playbook

## data-agent

- Scope:
  - frame extraction
  - label validation
  - train/val/test split
  - data health report
- Input:
  - raw data location
  - class definitions (`data/classes.yaml`)
- Output:
  - dataset under `data/images/` and `data/labels/`
  - quality report under `reports/metrics/`
- Done criteria:
  - no illegal class id
  - no out-of-bound boxes
  - no split leakage

## train-agent

- Scope:
  - model training
  - hyperparameter experiments
  - artifact management
- Input:
  - cleaned dataset
  - `configs/train.yaml`
- Output:
  - training artifacts under `models/weights/`
  - run metrics under `reports/metrics/`
- Done criteria:
  - reproducible run with fixed seed
  - baseline metric reached

## eval-agent

- Scope:
  - offline validation
  - per-class analysis
  - error case export
- Input:
  - candidate model
  - `configs/eval.yaml`
- Output:
  - evaluation summary JSON
  - confusion matrix and error-case index
- Done criteria:
  - report supports release decision

## deploy-agent

- Scope:
  - ONNX export
  - optional TensorRT conversion
  - runtime benchmark
- Input:
  - best candidate model
  - `configs/infer.yaml`
- Output:
  - exported models in `models/exports/`
  - latency/fps benchmark report
- Done criteria:
  - deployment target meets throughput and latency goals

## qa-agent

- Scope:
  - A/B regression against stable baseline
  - quality gate enforcement
  - release recommendation
- Input:
  - candidate and baseline metrics
  - threshold policy from `MILESTONES.md`
- Output:
  - regression gate report
  - release decision
- Done criteria:
  - critical classes and system constraints pass

## Collaboration Contract

- Shared config root: `configs/`
- Shared artifact locations: `models/`, `reports/`
- Handoff order:
  - data-agent and train-agent bootstrap in parallel
  - train-agent -> eval-agent -> deploy-agent
  - qa-agent is final release gate
