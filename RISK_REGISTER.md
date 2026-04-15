# Risk Register and Mitigation

## Small Object Degradation

- Risk:
  - signs occupy few pixels, reducing recall.
- Monitoring:
  - track AP for small-object buckets separately.
- Mitigation:
  - higher resolution training
  - small-object oversampling
  - targeted augmentation

## Night and Weather Robustness

- Risk:
  - distribution shift under low light or rain/fog.
- Monitoring:
  - maintain day/night/weather segmented validation.
- Mitigation:
  - collect difficult-scene data
  - domain augmentation

## Edge Compute Bottleneck

- Risk:
  - real-time throughput may fail on embedded targets.
- Monitoring:
  - runtime profile for preprocess/infer/postprocess.
- Mitigation:
  - lightweight model fallback
  - ONNX/TensorRT optimization
  - tuned thresholds and batching strategy

## Data Drift

- Risk:
  - traffic sign distribution changes over time.
- Monitoring:
  - periodic sample audit and metric drift trend.
- Mitigation:
  - monthly relabeling cycle
  - scheduled retraining and A/B gate
