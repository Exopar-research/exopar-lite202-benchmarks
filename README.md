# EXOPAR Lite202 Benchmarks

EXOPAR Lite202 is an independent language model research project.

In a single-seed pilot on an NVIDIA A100-SXM4-80GB, Lite202 used
32.2% fewer parameters and finished training 23.2% sooner than
the TF_CLA3 baseline. FineWeb-Edu validation perplexity was
46.324 for Lite202 and 45.992 for the baseline.

Both models reached 1,000,005,632 committed training targets using seed 61.

## Learning curve

![FineWeb-Edu validation perplexity versus training tokens](validation-curve.png)

The curve uses a fixed subset of 32,768 FineWeb-Edu validation targets.
The benchmark table reports full validation results.

## Benchmark results

![Lite202 and TF_CLA3 benchmark table](benchmark-table.png)

## Training efficiency and inference

![Validation perplexity versus training time](validation-vs-training-time.png)

![Training efficiency comparison](efficiency-comparison.png)

![Cached inference throughput and memory](cached-inference.png)
