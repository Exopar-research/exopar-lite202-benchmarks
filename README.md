# EXOPAR Lite202 Benchmarks

**EXOPAR Lite202** (`202.17M` parameters) is an independent language model architecture research project evaluating parameter, compute, and memory efficiency during pretraining and cached autoregressive inference.

In a controlled 1B-token single-seed pilot (`seed 61`, `1,000,005,632` committed targets) on a single **NVIDIA A100-SXM4-80GB** against a `298.40M`-parameter Cross-Layer Attention Transformer baseline (**TF_CLA3**):

* **32.2% fewer trainable parameters** (`202.166M` vs. `298.395M`) and **29.9% lower peak training VRAM** (`4.24 GiB` vs. `6.06 GiB`).
* **23.2% faster wall-clock training** (`7.71 h` vs. `10.04 h`), achieving **+30.2% higher training throughput** (`36,017` vs. `27,661` tokens/s).
* **+33.5% to +34.3% faster cached autoregressive decoding** (`88.6` vs. `66.1` tok/s at Batch 1; `340.6` vs. `253.6` tok/s at Batch 4) and **~182 MiB lower total FP16 inference footprint** (`weights + KV cache`) across standard sequence lengths.
* **Competitive in-domain & stronger out-of-distribution perplexity:** matches **FineWeb-Edu** full validation perplexity within **0.7%** (`46.324` vs. `45.992`) while achieving **2.5% lower zero-shot perplexity on WikiText-103** (`109.254` vs. `112.042`).

![Pareto efficiency, OOD generalization, and total inference footprint](<Code_Generated_Image.png>)

---

## Summary Benchmark Table (1B Committed Tokens · Seed 61)

| Metric | TF_CLA3 Baseline | EXOPAR Lite202 | Change vs. Baseline |
| :--- | ---: | ---: | ---: |
| **Trainable parameters (millions)** | 298.395 | **202.166** | **−32.2%** |
| **FineWeb-Edu validation PPL** *(262,144 targets)* ↓ | **45.992** | 46.324 | +0.7% |
| **WikiText-103 zero-shot OOD PPL** *(247,288 targets)* ↓ | 112.042 | **109.254** | **−2.5%** |
| **Training wall-clock time (hours)** ↓ | 10.04 | **7.71** | **−23.2%** |
| **Training throughput (tokens/s)** ↑ | 27,661 | **36,017** | **+30.2%** |
| **Peak allocated training VRAM (GiB)** ↓ | 6.06 | **4.24** | **−29.9%** |
| **Prefill throughput, Batch 4 · 480 tok (k tok/s)** ↑ | 118.0 | **152.7** | **+29.4%** |
| **Decode throughput, Batch 4 · 480 tok (tok/s)** ↑ | 253.9 | **339.7** | **+33.8%** |
| **Nominal KV cache (KiB/token)** ↓ | **10.125** | 13.500 | +33.3% *(offset by −183.5 MiB FP16 weights)* |

> **Pilot Protocol:** Both arms were trained on identical token ordering (`seed 61`) up to `1,000,005,632` committed targets on an `NVIDIA A100-SXM4-80GB`. Test sets remained sealed at this milestone.

---

## Efficiency & Perplexity Profile

![Complete efficiency and perplexity profile at 1B tokens](<Code_Generated_Image (1).png>)

---

## Learning Dynamics & Wall-Clock Convergence

![FineWeb-Edu validation perplexity throughout training](validation-curve.png)

![Validation perplexity versus cumulative training time](validation-vs-training-time.png)

*Intermediate learning curves track a fixed deterministic subset of `32,768` FineWeb-Edu validation targets across `241` logged checkpoints per arm. Full-validation numbers in the summary table evaluate `262,144` FineWeb-Edu targets and `247,288` WikiText-103 targets.*

---

## Cached Autoregressive Inference (`FP16 AMP`)

![Cached inference throughput and memory](cached-inference.png)

*Throughput values report the median of three warm, GPU-synchronized timings per configuration generating `32` new tokens per sequence. While `TF_CLA3` shares KV projections across 3 layers (`10.125` vs. `13.500` KiB/token), `EXOPAR Lite202` saves `183.5 MiB` in FP16 model weights (`385.6 MiB` vs. `569.1 MiB`), yielding a smaller combined GPU memory footprint (`weights + KV cache`) up to ~55k context tokens at Batch 1.*
