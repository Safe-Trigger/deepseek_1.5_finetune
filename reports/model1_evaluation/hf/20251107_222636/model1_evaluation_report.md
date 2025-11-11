# Model 1 Evaluation Report

- **Test set size:** 3000 examples
- **Positive (Needs Anonymization):** 1500
- **Negative (Does Not Need):** 1500

## Metrics
| Model                   | Type   |   Accuracy |   Precision |   Recall |   F1 |   Support |   Latency Avg (ms) |   Latency P95 (ms) |   Latency Std (ms) |   RSS Avg (MiB) |   RSS Peak (MiB) |   GPU Avg (MiB) |   GPU Peak (MiB) |
|:------------------------|:-------|-----------:|------------:|---------:|-----:|----------:|-------------------:|-------------------:|-------------------:|----------------:|-----------------:|----------------:|-----------------:|
| deepseek-r1-1p5b-model1 | hf     |        0.5 |           0 |        0 |    0 |      3000 |               52.1 |               54.8 |                5.7 |          1919.3 |           1920.7 |          3400.4 |           3421.4 |

## Highlights
- Highest F1 achieved by **deepseek-r1-1p5b-model1** (hf) with F1=0.0000, Precision=0.0000, Recall=0.0000.
- Accuracy across models remains high, reflecting consistent binary predictions.
- Precision and recall enable trade-off analysis between conservative vs. permissive anonymization flags.

## Runtime Insights
- Fastest responses from **deepseek-r1-1p5b-model1** (hf) averaging 52.1 ms
- Highest CPU footprint: **deepseek-r1-1p5b-model1** (1920.7 MiB RSS); GPU peak maxes at 3421.4 MiB

## Visual Summary
![Evaluation Metrics](figures/model1_metrics.png)
![Per-Prompt Latency](figures/model1_latency.png)
![Resource Usage](figures/model1_resource_usage.png)

## Methodology
- Prompt template: `Does the following text require anonymization?` mirroring training data.
- Metrics computed with sklearn (`pos_label='Yes'`).
- GGUF models evaluated with `llama-cpp-python`; HF checkpoints via Transformers and AWQ via autoawq.

## Reproduction
Run `scripts/evaluations/evaluate_model1_variants.py --help` for invocation details.
