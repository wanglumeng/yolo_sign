# Overall Architecture

```mermaid
flowchart LR
  dataSource[RawData_VideoAndImages] --> dataPrep[DataPrep_AndLabeling]
  dataPrep --> dataset[YOLODataset_TrainValTest]
  dataset --> trainService[TrainingService]
  trainService --> modelRegistry[ModelRegistry_WeightsAndConfigs]
  modelRegistry --> evalService[EvaluationService]
  evalService --> reportCenter[ReportCenter_MetricsAndErrorCases]
  modelRegistry --> exportService[ExportService_ONNX_TensorRT]
  exportService --> inferService[InferenceService_APIAndCLI]
  inferService --> downstream[Downstream_PerceptionFusion]
  inferService --> runtimeMonitor[RuntimeMonitor_LogsAndLatency]
  reportCenter --> retrainLoop[DataFeedback_RetrainLoop]
  runtimeMonitor --> retrainLoop
  retrainLoop --> dataPrep
```

## Layer Mapping

- Data layer: `scripts/data_prepare.py`, `scripts/data_quality.py`, `data/`
- Training layer: `src/train.py`, `configs/train.yaml`
- Evaluation layer: `src/eval.py`, `configs/eval.yaml`, `reports/metrics/`
- Deployment layer: `src/infer.py`, `models/exports/`, `configs/infer.yaml`
- Regression and release layer: `scripts/regression_gate.py`, `MILESTONES.md`
