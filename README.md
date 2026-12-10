# EXOPAR Lite202
## Compact pretraining and continuous factual adaptation

EXOPAR Research benchmarks two ways to reduce the hardware cost of building and maintaining a language model. **Lite202** is a 202.17M-parameter backbone. **Drift-Locked Continual Adaptation (DLCA)** adds a separate, persistent memory for corrections supplied as text.

- **Train and serve a smaller model.** In a matched 1-billion-token pilot on one A100, Lite202 trained in **7.71 hours** with **4.24 GiB** peak allocated training VRAM. It used **32.2% fewer parameters**, trained in **23.2% less time**, and decoded **33.5–34.3% faster** across four cached inference settings.
- **Update facts without backpropagation.** On one 16 GB Tesla T4, Lite202 + DLCA retained **128 of 128 target facts in each of 24 synthetic worlds** after 256 subsequent corrections. The entity specificity gap was **+100.0 percentage points**, and the backbone weights stayed frozen.
- **Size compute and knowledge storage separately.** Approximately **385.6 MiB** of FP16 backbone weights and the measured training allocation make **8–16 GB GPUs** a candidate tier for validation. A deployment can keep weights and the active KV cache on the GPU, cache retrieved records in host RAM, and persist the growing feedback store on local NVMe. The GPU measurements and the proposed storage tiers have separate evidence below.

### At a glance

| | Pillar I · EXOPAR 41 | Pillar II · EXOPAR 45 |
|---|---|---|
| Question | How efficiently does Lite202 train from scratch and serve cached inference? | How reliably can a frozen backbone acquire and retain facts from text feedback? |
| Design | One matched seed, 1,000,005,632 targets per arm, A100-SXM4-80GB | 24 matched worlds × 11 systems, 264 verified runs, Tesla T4 |
| Result | 4.24 vs. 6.06 GiB peak allocated training VRAM and 36,017 vs. 27,661 training tokens/s | 128.0/128 retained and +100.0 pp specificity for DLCA with zero gradient steps |
| Quality and scope | FineWeb-Edu validation PPL 46.324 vs. 45.992. WikiText-103 zero-shot PPL 109.254 vs. 112.042 | Unconstrained answers on held-out phrasings of synthetic facts. The backbone stays fixed during updates |
| Hardware economics | 2.33 A100 GPU-hours saved at the 1B milestone and 183.54 MiB smaller FP16 weights | 0.208 T4 hours of recorded evaluator time for 24 worlds. Growing the external store is a host RAM and NVMe deployment opportunity |

## 1. EXOPAR 41 — 1B-token pretraining and cached inference benchmarks

### Experimental controls and model geometry

Both arms trained from scratch on the same token stream from a pinned FineWeb-Edu revision, with **seed 61**, the GPT-2 BPE tokenizer (**50,257** entries), and **512-token** sequences. Each completed **122,071 optimizer steps** and **1,000,005,632 committed training targets** on an **NVIDIA A100-SXM4-80GB**. Test sets remained sealed at the milestone.

| Geometry | TF_CLA3 | EXOPAR Lite202 |
|---|---:|---:|
| Layers | 18 | 12 |
| Model width | 1,152 | 1,152 |
| Query heads | 12 | 12 |
| Feed-forward width | 3,456 | 3,200 |
| Total trainable parameters | 298,395,360 | 202,165,637 |
| Non-embedding parameters | 268,785,888 | 172,556,165 |

TF_CLA3 is an optimized Transformer control with RoPE, RMSNorm, Q/K normalization, SwiGLU, and active cross-layer KV sharing. Lite202 is evaluated as a black-box backbone at the geometry shown above.

### Complete pretraining, validation, and memory results

All changes use TF_CLA3 as the denominator. PPL is perplexity and lower values indicate better predictive performance on the stated evaluation stream.

| Metric | TF_CLA3 | EXOPAR Lite202 | Lite202 change |
|---|---:|---:|---:|
| Trainable parameters (millions) ↓ | 298.395 | **202.166** | **−32.2%** |
| Non-embedding parameters (millions) ↓ | 268.786 | **172.556** | **−35.8%** |
| FineWeb-Edu full validation PPL, 262,144 targets ↓ | **45.992** | 46.324 | +0.332 PPL (+0.7%) |
| WikiText-103 zero-shot validation PPL, 247,288 targets ↓ | 112.042 | **109.254** | **−2.788 PPL (−2.5%)** |
| Training wall time (hours) ↓ | 10.04 | **7.71** | **−23.2%**, 2.33 GPU-hours saved |
| Training throughput (tokens/s) ↑ | 27,661 | **36,017** | **+30.2%** |
| Peak allocated training VRAM (GiB) ↓ | 6.06 | **4.24** | **−29.9%** |
| Nominal FP16 KV payload (KiB/token) ↓ | **10.125** | 13.500 | +3.375 KiB/token (+33.3%) |
| FP16 model weights (MiB) ↓ | 569.14 | **385.60** | **−183.54 MiB** |
| Modeled FP16 weights + KV at batch 1, 512 tokens (MiB) ↓ | 574.20 | **392.35** | **−181.85 MiB** |

On this seed, Lite202 used **96.2M fewer parameters** and showed lower PPL on the zero-shot WikiText-103 transfer evaluation. FineWeb-Edu full validation PPL was **0.332 higher**. The fixed-subset learning curves report **241 checkpoints** on **32,768 FineWeb-Edu validation targets**, with log-scale full-run and linear 250M–1B views.

![Matched A100 training, validation perplexity and modeled FP16 inference memory](exopar41-pareto-and-footprint.png)

![Relative changes in model size, A100 training, decoding, validation perplexity and KV payload](exopar41-efficiency-profile.png)

![FineWeb-Edu validation PPL over training tokens, with full-run and 250M to 1B views](validation-curve.png)

![FineWeb-Edu validation PPL versus cumulative A100 training time](validation-vs-training-time.png)

### Complete cached autoregressive inference results

FP16 AMP, **32 generated tokens per sequence**, median of **three warm GPU-synchronized timings**. Prefill counts prompt tokens and decode counts generated tokens. Cache is the measured resident cache after decode.

| Batch · prompt | TF_CLA3 prefill (tok/s) | Lite202 prefill (tok/s) | Change | TF_CLA3 decode (tok/s) | Lite202 decode (tok/s) | Change | TF_CLA3 cache (MiB) | Lite202 cache (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 · 128 tokens | 8,100 | **10,800** | +33.3% | 66.3 | **88.5** | +33.5% | 1.6 | 2.1 |
| 1 · 480 tokens | 30,100 | **39,600** | +31.6% | 66.1 | **88.6** | +34.0% | 5.1 | 6.8 |
| 4 · 128 tokens | 32,200 | **42,800** | +32.9% | 253.6 | **340.6** | +34.3% | 6.3 | 8.5 |
| 4 · 480 tokens | 118,000 | **152,700** | +29.4% | 253.9 | **339.7** | +33.8% | 20.2 | 27.1 |

![A100 cached inference prefill, decode throughput and measured cache size](cached-inference.png)

### GPU economics and deployment sizing

At the same A100 hourly rate, **7.71 vs. 10.04 hours** gives a **1.30×** ratio of baseline time to Lite202 time. At an hourly GPU rate of *r*, the measured time difference saves **2.33 × r** per 1B-token run before ancillary costs. Different GPUs require separate throughput and cost measurements.

The nominal batch-one inference memory model adds FP16 weight MiB to `context tokens × KV KiB/token ÷ 1,024`. Lite202 saves **181.9 MiB** at **512 tokens** and about **75.5 MiB** at **32,768 tokens**. Its 183.54 MiB smaller weights offset its steeper cache slope until approximately **55.6k tokens**. The crossover is a payload estimate. The timed prompts were 128 and 480 tokens, so longer contexts in the figure illustrate memory sizing.

The **4.24 GiB** training peak measures allocated memory on the A100. Weights-plus-cache estimates cover two inference allocations. A fit check on an **8–16 GB** card also needs allocator reserve, runtime workspaces, kernel support, batch size and the target context length. The A100 results provide a case for testing consumer, workstation, and edge cards with those settings. [NVIDIA A100 specifications](https://www.nvidia.com/en-us/data-center/a100/)

## 2. EXOPAR 45 — Online fact adaptation, entity specificity, and interference retention

### Matched-world protocol

A single **16 GB NVIDIA Tesla T4** ran **24 matched worlds**, seeds **45200–45223**, across **11 systems** for **264 hash-verified runs**. The benchmark restored the applicable EXOPAR 41 1B checkpoints and verified their SHA-256 digests.

1. **Acquire.** Each world pre-teaches **8 anchor facts** with **4 exposures** each, then teaches up to **128 entity–attribute facts** using **4 exposures per fact** and **8 balanced color labels**. At full load, three held-out phrasings per fact yield **384 queries**. The held-out templates vary wording, including relation paraphrases such as *lower gate* → *gate on the lower side*, while preserving literal entity names and numeric identifiers. A fact is correct when unconstrained greedy next-token generation produces the exact answer on at least **2 of 3** phrasings.
2. **Interfere.** The system processes **256 unrelated corrections** after acquisition. Training replay is suspended during this phase. A target counts as retained when it meets the exact-answer threshold both before and after the interference.
3. **Test entity binding.** A paired foil stream teaches the identical answer and relation for a sibling entity with one directional modifier changed (**North, South, East, West**). The **entity specificity gap** is correct-entity open-answer accuracy minus wrong-entity foil open-answer accuracy, in percentage points. Near-zero gaps indicate little measured entity-specific advantage under this control.
4. **Probe stability.** Separate probes cover **16 fact revisions**, **1, 4, 16, and 32 exposures per fact**, nearby open answers, serialization roundtrips, and a **32,768-target FineWeb-Edu diagnostic**.

The gradient-based arms share a **one-step-per-event** budget. LoRA uses **rank 8**, **alpha 16**, the **FFN down-projections in the last four blocks**, and **learning rate 2e−3**. LoRA + Replay samples up to **3 prior examples** per event when enabled. Bounded in-context learning uses the last **8 items**. The pinned GRACE operator uses `google/t5-small-ssm-nq` and **one step/event**. The original paper used **100 gradient iterations per input** for adaptor-based editors. The exact-key oracle receives the structured **(entity, relation)** tuple, while DLCA receives raw prompt text and accesses its stored feedback with **0 gradient steps**. [GRACE paper and protocol](https://papers.nips.cc/paper_files/paper/2023/file/95b6e2ff961580e03c0a662a63a71812-Paper-Conference.pdf)

### Complete 11-system results at 128 target facts

Counts average across 24 matched worlds. Approximate T4 pace is the supplied benchmark estimate for 24 worlds. The receipt sum is the recorded evaluator elapsed time across the 24 worlds, excluding setup overhead. Specificity is an accuracy difference, so a negative value favors the foil by the stated amount.

| System and operator | Params | Grad steps/event | Initially correct / 128 | Retained / 128 (%) | Final gap (pp) | Nearby answers changed | Approx. T4 pace (h) | Receipt sum (h) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Lite202 · DLCA** (`lite202:dlca`) | 202.2M | **0** | **128.0** | **128.0 (100.0%)** | **+100.00** | 0.09% | 0.22 | 0.20792 |
| Exact-key oracle (`lite202:key_value`) | 202.2M | 0 | 128.0 | 128.0 (100.0%) | +100.00 | 0.00% | 0.12 | 0.10340 |
| Lite202 · bounded ICL (`lite202:icl`) | 202.2M | 0 | 15.9 | 13.2 (10.3%) | +0.07 | 41.52% | 0.60 | 0.59838 |
| SmolLM2-360M · LoRA + Replay (`smollm2:lora_replay`) | ~362M | 1 | 22.0 | 4.7 (3.7%) | +0.10 | 75.23% | 1.05 | 1.07116 |
| TF_CLA3 · LoRA + Replay (`tf_cla3:lora_replay`) | 298.4M | 1 | 22.6 | 4.5 (3.5%) | −0.49 | 82.41% | 0.72 | 0.70836 |
| Lite202 · LoRA + Replay (`lite202:lora_replay`) | 202.2M | 1 | 21.0 | 2.8 (2.2%) | +0.13 | 84.75% | 0.56 | 0.58045 |
| Qwen2.5-0.5B · LoRA + Replay (`qwen25:lora_replay`) | ~494M | 1 | 27.3 | 2.6 (2.0%) | −0.07 | 85.97% | 0.83 | 0.86028 |
| Lite202 · LoRA, no replay (`lite202:lora`) | 202.2M | 1 | 17.3 | 2.1 (1.6%) | +0.40 | 86.11% | 0.57 | 0.57591 |
| T5-Small-SSM-NQ · GRACE (`t5_small:grace`) | ~77M FP32 | 1 | 0.3 | 0.3 (0.2%) | +0.00 | 0.00% | 2.35 | 2.45885 |
| T5-Small-SSM-NQ · frozen (`t5_small:frozen`) | ~77M FP32 | 0 | 0.3 | 0.3 (0.2%) | +0.00 | 0.00% | 0.83 | 0.86039 |
| Lite202 · frozen (`lite202:frozen`) | 202.2M | 0 | 0.0 | 0.0 (0.0%) | +0.00 | 0.00% | 0.16 | 0.13945 |

Across the tested LoRA recipes, **2.1–4.7 of 128** facts survived interference and final specificity gaps ranged from **−0.49 to +0.40 pp**. GRACE at one step/event matched frozen T5 across **312** matched stage-world comparisons on the reported answer metrics. The oracle comparison quantifies performance with structured keys on this task.

![Retained facts and final entity specificity across all 11 systems](exopar45-retention-and-specificity.png)

<details>
<summary>Descriptive 95% matched-world bootstrap intervals</summary>

| System | Retained facts / 128 | Final entity specificity gap (pp) |
|---|---:|---:|
| Lite202 · DLCA | 128.000–128.000 | 100.000–100.000 |
| Exact-key oracle | 128.000–128.000 | 100.000–100.000 |
| Lite202 · bounded ICL | 12.250–14.125 | −0.043 to +0.163 |
| SmolLM2 · LoRA + Replay | 3.417–5.958 | −0.423 to +0.618 |
| TF_CLA3 · LoRA + Replay | 2.916–6.208 | −0.879 to −0.087 |
| Lite202 · LoRA + Replay | 1.375–4.292 | −0.477 to +0.727 |
| Qwen2.5 · LoRA + Replay | 1.333–3.917 | −0.857 to +0.760 |
| Lite202 · LoRA | 1.000–3.501 | −0.076 to +0.922 |
| T5 · GRACE | 0.125–0.542 | 0.000–0.000 |
| T5 · frozen | 0.125–0.542 | 0.000–0.000 |
| Lite202 · frozen | 0.000–0.000 | 0.000–0.000 |

Endpoints are rounded from the recorded percentile bootstrap over matched worlds. Identical outcomes across the sampled worlds yield point intervals on this benchmark.

</details>

### Acquisition, interference, dose, and revision

- **Acquisition and interference.** DLCA met the acquisition criterion for all **8, 32, and 128 targets** at the tested loads and retained all **128** at each **0, 16, 64, and 256** interference checkpoint across the 24 worlds. At full load before and after the interference phase, it answered **384/384** target queries, **0/384** matched wrong-entity queries, and **24/24** anchor queries correctly in every world.
- **Feedback dose.** On the separate **8-fact** cohort, one exposure yielded **574/576** exact open answers (**99.65%**) and a **+99.65 pp** specificity gap (95% interval **98.96–100.00 pp**). All 8 facts met the two-of-three criterion in every world. At **4, 16, and 32** exposures, open accuracy and specificity reached **100%** and **+100 pp**, respectively.
- **Revisions and reload.** DLCA overwrote **384 of 384** previously correct bindings across **16 revisions per world**, taught with four exposures each. The recorded serialization roundtrip restored two sampled probes with a maximum choice log-probability difference of **0**.
- **Locality and base drift.** DLCA changed **0.087%** of sampled nearby top answers (descriptive 95% interval **0.000–0.260%**). On the **32,768-target** FineWeb-Edu backbone diagnostic logged for seed 45200, PPL was **48.674 before and after** adaptation. The **46.324** score above comes from the separate **262,144-target** EXOPAR 41 evaluation.

![DLCA and matched controls across acquisition load, interference, exposure dose, and revisions](exopar45-stream-dynamics.png)

### Why matched foils matter

Let $m_\theta(q,a)$ be the score margin for answer $a$ on query $q$, and let $L$ be the loss on one feedback example. For a small update with learning rate $\eta$, the margin change is approximately

$$
\Delta m(q,a) \approx -\eta\,\nabla_\theta m_\theta(q,a)^\top\nabla_\theta L.
$$

Here $\theta$ denotes the coordinates being trained, such as the LoRA adapters. An update can move margins in the same direction for the taught entity and a similar sibling when the queries share features. Raw accuracy can then rise with little measured gain in correct-entity advantage. The foil gap measures that advantage under matched answer and relation labels. The equation gives an intuition for shared-weight interference and the benchmark measures its outcomes.

DLCA performs **semi-parametric, surprise-gated associative slot adaptation**. A frozen backbone supplies base scores, and the external memory can change an answer score when a query retrieves a relevant correction. At operator level, the resulting score can be described as $s_0(q,a) + \Delta s(q,a;M)$ for memory state $M$. A memory write changes $M$ while the backbone parameters stay fixed. Preservation of the base diagnostic establishes backbone stability. Measuring ordinary-text behavior with retrieval enabled requires a separate evaluation.

### T4 runtime and tiered memory economics

The approximate benchmark pace gives **0.22 hours** for DLCA, **0.56–1.05 hours** for the tested LoRA + Replay arms (**2.5–4.8×** as long), and **2.35 hours** for one-step GRACE (**10.7×**). The receipt sums give **0.20792 hours** for DLCA, **0.58045–1.07116 hours** for those replay arms (**2.79–5.15×**), and **2.45885 hours** for GRACE (**11.83×**). The 264 receipts sum to **8.16455 T4 hours** across all systems. These are aggregate evaluator times for the matched stream protocol. Query latency requires a separate measurement.

The fixed FP16 weights consume **385.60 MiB**. At 128 targets, median serialized state before interference was **50,539 bytes (49.35 KiB)** for DLCA and **14,114 bytes (13.78 KiB)** for the exact-key control. The external store grows with feedback. Keeping a working set in host RAM and durable records on NVMe is a deployment design to test. GPU memory still depends on active context, batch and runtime buffers. Host lookup latency, storage throughput, and recall as the store grows determine the workable capacity and cost. [NVIDIA T4 specifications](https://www.nvidia.com/en-us/data-center/tesla-t4/)

![T4 runtime versus retention and proposed GPU, RAM and NVMe memory tiers](exopar45-hardware-and-speed.png)

[Full EXOPAR 45 report and study figures](exopar45/README.md)

## 3. Application horizons and architecture roadmap

| Horizon | What the architecture could support | What to validate next |
|---|---|---|
| Private on-premise enterprise | Run inference and absorb daily operating updates within local infrastructure for healthcare, pharma, legal, and finance workflows. Keep sensitive records inside the organization’s controlled data boundary. | Domain accuracy, access isolation, audit logging, and reliable latency on target workloads. |
| Auditable knowledge and revision | Version editable facts, record their provenance, and revise or remove post-deployment records at the memory layer. This creates a practical path to scoped deletion and unlearning controls. | Verify propagation through indexes, caches, backups, logs, and outputs. Evaluate separately any data already encoded in model weights. |
| Edge, industrial, and autonomous systems | Pair a **sub-400 MiB FP16 backbone** with an **8–16 GB-class module** and local RAM/NVMe storage for continuing updates in low-connectivity environments. | Measure end-to-end memory headroom, lookup latency, power, and reliability at gigabyte-scale store sizes under realistic workloads. |
| Wake–Sleep consolidation | **Wake** captures a correction in external memory during active operation with zero backpropagation. **Sleep** would optionally distill approved, stable facts into the backbone during scheduled background jobs. | Assess rollback, regression tests, data lifecycle controls, and retention after consolidation before releasing updated weights. |

## 4. Reproducibility provenance, scope, and contact

- **EXOPAR 41 provenance.** Seed **61**, pinned FineWeb-Edu revision, common tokenizer and token order, **122,071 steps** and **1,000,005,632 committed targets** per arm. Scope is one paired A100 run with sealed test sets. The zero-shot WikiText-103 result is one transfer validation result.
- **EXOPAR 45 provenance.** **264 verified world receipts** for seeds **45200–45223** across 11 systems, with SHA-256 verification against the tested checkpoints. Matched-world bootstrap intervals describe variability across these synthetic worlds. The experiment holds the entity names and numeric identifiers in the prompts, uses a fixed relation family and single-token color answers, and measures one online update budget. Unseen entity aliases, independent backbones and ordinary text with active retrieval are follow-up evaluations.
- **Next controlled comparison.** Hold the backbone, feedback, memory budget and readout fixed while comparing DLCA to a simple raw-text retriever, then stress-test on fresh templates, unseen aliases, and larger stores.
- **Attribution and contact.** EXOPAR Research (`Exopar-research`). Use GitHub Issues for benchmark questions and **exopar.research@proton.me** for inquiries. [GitHub Issues](https://github.com/Exopar-research/exopar-lite202-benchmarks/issues)
