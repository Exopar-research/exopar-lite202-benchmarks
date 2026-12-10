# EXOPAR Lite202

**A smaller language model with a memory for corrections.**

Imagine a specialist with a notebook. The specialist knows how to read a
question and explain an answer. When a fact changes, they write down the
correction and look it up when it comes up again. EXOPAR explores that
division of work. **Lite202** is the compact language model. **DLCA** stores
corrections and retrieves relevant ones when a question arrives.

For example, someone could teach the system that the lower gate at Quartz
Bay is blue. Later, the memory can retrieve that correction when asked,
“What color is Quartz Bay’s lower gate?” The language model's weights stay
fixed while the memory is updated.

## What we measured

| Study | Main result | Setting |
|---|---|---|
| **EXOPAR 41 · model efficiency** | **32.2% fewer parameters**, **29.9% lower peak training GPU memory** and **23.2% less training time** than TF_CLA3 | One matched seed, 1B training tokens, NVIDIA A100-SXM4-80GB |
| **EXOPAR 45 · factual memory** | **128 of 128 facts retained** after 256 subsequent feedback events in **every one of 24 worlds** | Synthetic facts, held-out question phrasings and a matched wrong-entity control, NVIDIA T4 |

## Lite202 · a compact language model

Lite202 has **202.2 million parameters**. The comparison model, TF_CLA3,
has **298.4 million**. The pilot compared both models using the same
token order and training target. Lite202 trained in **7.71 hours**
versus **10.04 hours** for TF_CLA3.

![Training time, throughput, model size and GPU memory relative to TF_CLA3](efficiency-comparison.png)

The models achieved similar validation scores on FineWeb-Edu.
Lite202's perplexity was **46.324** versus **45.992** for TF_CLA3.
On WikiText-103 it was **109.254** versus **112.042**, where lower is
better. Perplexity measures how well the model predicts the next token
on the evaluation text. These are single-seed validation results.

In four measured cached-inference settings on the A100, Lite202
generated tokens at about **34% higher throughput**. Its attention
cache used **33.3% more memory per token**. The balance between
model weight size and cache memory depends on batch size and context length.

<details>
<summary>EXOPAR 41 figures and benchmark details</summary>

![Full one-billion-token benchmark table](benchmark-table.png)

![FineWeb-Edu validation perplexity versus training tokens](validation-curve.png)

![FineWeb-Edu validation perplexity versus training time](validation-vs-training-time.png)

![Cached inference throughput and measured cache size](cached-inference.png)

Both arms completed 1,000,005,632 training targets with seed 61. The
learning curves use 32,768 FineWeb-Edu validation targets. The full
evaluation uses 262,144 FineWeb-Edu targets and 247,288 WikiText-103
targets. Inference measurements use FP16 AMP, batch sizes 1 and 4,
prompt lengths 128 and 480, and 32 generated tokens per sequence.

</details>

## DLCA · a memory for new facts

DLCA stores feedback examples, searches them using the wording of a new
query, and can raise the score of a retrieved answer. Adding a correction
takes **zero optimizer steps**.

![Facts retained and correct-entity advantage across all eleven systems](exopar45/exopar45-final-comparison.png)

- **Retention.** Lite202 + DLCA retained all 128 target facts in each of
  24 synthetic worlds after 256 later feedback events about other facts.
  Lite202 with LoRA and replay retained **2.8 of 128** on average under
  the tested recipe, with replay suspended during the retention phase.
- **Specificity.** The **+100 percentage-point** gap compares teaching
  the right fact for the queried entity with teaching the same answer for
  a different entity. DLCA took raw queries as input. The exact-key
  control received the structured entity–relation key and also retained
  all 128 facts.
- **Scope.** The test varies question phrasing while preserving literal
  entity names and numeric identifiers. Its findings cover this generated
  task and set of relations. Ordinary-text behavior with retrieval enabled
  and generalization to unseen entity aliases remain open questions.

[Read the full EXOPAR 45 report, with acquisition, retention, feedback-dose and locality figures](exopar45/README.md)
