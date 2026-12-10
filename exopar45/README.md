# EXOPAR 45 factual memory benchmark

Lite202 with DLCA retained **128 of 128 target facts in every one of 24 matched
synthetic worlds** after 256 subsequent feedback events. DLCA located stored
corrections from raw query text with a frozen language-model backbone and
zero optimizer steps. It matched an exact-key dictionary that received
structured entity–relation keys.

![Facts retained and correct-entity advantage for all eleven systems](exopar45-final-comparison.png)

## Benchmark setup

- Eleven systems ran on the same 24 generated worlds on a Tesla T4.
- The main stream used four feedback presentations per target fact.
  At maximum load, each world had 128 target facts and 256 later corrections
  about other facts. LoRA replay was suspended during the retention phase.
- A fact counted as correct when the top unrestricted answer token matched on
  at least two of three held-out prompt phrasings. Retention counts facts
  that met that criterion before and after the intervening feedback.
- The specificity gap is open-answer accuracy after correct-entity
  feedback minus accuracy on the same test queries after matched feedback
  with the same answer and a different entity.
- Intervals are descriptive 95% bootstrap intervals over the 24 matched worlds.

## Results at 128 target facts

| System | Initially correct / 128 | Retained after 256 / 128 | Final specificity gap (pp) | Nearby answers changed |
|---|---:|---:|---:|---:|
| Lite202 + DLCA | 128.0 | 128.0 | +100.00 | 0.09% |
| Exact-key lookup | 128.0 | 128.0 | +100.00 | 0.00% |
| Lite202 in-context | 15.9 | 13.2 | +0.07 | 41.52% |
| SmolLM2 + LoRA/replay | 22.0 | 4.7 | +0.10 | 75.23% |
| TF_CLA3 + LoRA/replay | 22.6 | 4.5 | -0.49 | 82.41% |
| Lite202 + LoRA/replay | 21.0 | 2.8 | +0.13 | 84.75% |
| Qwen2.5 + LoRA/replay | 27.3 | 2.6 | -0.07 | 85.97% |
| Lite202 + LoRA | 17.3 | 2.1 | +0.40 | 86.11% |
| T5 + GRACE (1 step) | 0.3 | 0.3 | 0.00 | 0.00% |
| T5 frozen | 0.3 | 0.3 | 0.00 | 0.00% |
| Lite202 frozen | 0.0 | 0.0 | 0.00 | 0.00% |

### Acquisition and retention

![Fact acquisition and retention at several loads and checkpoints](exopar45-capacity-retention.png)

Qwen2.5 had the highest initial fact count among the LoRA + replay arms,
at **27.3 of 128**. After 256 subsequent corrections it retained **2.6**.
Lite202 with replay retained **2.8**, with a final correct-entity advantage
of **+0.13 pp**
(95% descriptive interval **-0.48 to
+0.73 pp**). Raw correct counts include answers
that also occur in the wrong-entity condition.

### Feedback dose

![Entity-specific open-answer benefit by feedback dose](exopar45-feedback-dose.png)

On the separate **eight-fact** cohort, DLCA reached a **99.65 pp**
correct-entity advantage after one exposure per fact and **100 pp** after
four. In the 128-fact stream, DLCA correctly replaced **384
of 384** previously correct bindings across the 24 worlds.

### Locality

![Fraction of nearby queries whose top answer changed](exopar45-locality.png)

DLCA changed **0.09%** of sampled nearby open answers compared with its own
post-anchor baseline. Nearby queries involve related entities or other
attributes, and a top-token change is a measure of disturbance. The
FineWeb diagnostic evaluates the backbone directly. A broader locality
claim requires testing the active retrieval and readout on ordinary text.

## What this run establishes

DLCA stores feedback examples, matches raw query text to that memory,
and can prepend a retrieved example and boost the retrieved answer token.
The benchmark establishes recall under the tested names, relations,
held-out phrasings, and wrong-entity controls. The generated proper names
and numeric identifiers are preserved across the phrasings, and the task
uses a fixed family of relations and single-token color answers.

At maximum target load, the median serialized editor state was
**49.4 KiB** for DLCA and
**13.8 KiB** for the exact-key control.
Those are serialized state sizes before the subsequent feedback phase.
DLCA writes a stored example on every feedback event and grows with the stream.

The one-step GRACE arm matched frozen T5 on the reported answer metrics
across all 312 matched stage/world comparisons. The original paper used
its own datasets and editor settings. This run measures the one-step
configuration on this stream. [GRACE paper](https://arxiv.org/abs/2211.11031)

The next comparison should hold the backbone, feedback, memory budget,
and answer boost fixed while replacing DLCA retrieval with a simple
raw-text retriever. Testing both on fresh templates with unseen entity
aliases and relation phrasings would measure the contribution of the
retrieval rules beyond exact name and identifier matching.
