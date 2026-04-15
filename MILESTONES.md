# Milestones and Quality Gates

## M1: Data and Scaffold Ready

- Entry criteria:
  - directory structure complete
  - configs available
- Exit criteria:
  - data checks run successfully
  - scripts have CLI help and parse configs

## M2: Baseline Training Complete

- Entry criteria:
  - dataset split complete
  - class mapping frozen
- Exit criteria:
  - baseline model reproducible
  - initial training metrics produced

## M3: Evaluation Closed-loop

- Entry criteria:
  - candidate weights available
- Exit criteria:
  - per-class AP report generated
  - error-case set exported

## M4: Deployment Benchmark Complete

- Entry criteria:
  - best candidate selected
- Exit criteria:
  - ONNX export verified
  - latency and fps on target hardware measured

## M5: Release Gate Complete

- Entry criteria:
  - candidate benchmark and eval report available
- Exit criteria:
  - key class recall does not degrade by more than 2%
  - stable runtime with no critical errors
  - go/no-go decision documented
