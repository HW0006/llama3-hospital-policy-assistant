# Hospital policy assistant — SFT + RLHF/DPO

A two-stage fine-tuning project that turns a small open-source LLM into a hospital "policy assistant" — something staff could ask things like *"what's our protocol for a fall-risk patient?"* and get an answer grounded in the hospital's actual guidance documents, across six real public hospital-policy topics (CDC fall prevention, WHO hand hygiene, CDC sepsis recognition, SBAR handoff, CDC CLABSI prevention, AHRQ pressure-injury prevention).

Both notebooks fine-tune `Qwen/Qwen2.5-0.5B-Instruct` with LoRA on a free Colab T4 GPU.

## What this does

**Stage 1 — Supervised fine-tuning** ([`sft/finetune_llama3_qa.ipynb`](sft/finetune_llama3_qa.ipynb))
Fine-tunes the base model on 34 passage/question/answer examples. The training format is: *given this passage, answer this question using only the passage.* This teaches the model the basic skill of extracting a grounded answer instead of making one up.

**Stage 2 — Reward design + RLHF/DPO** ([`rlhf/dpo_healthcare_qa.ipynb`](rlhf/dpo_healthcare_qa.ipynb))
Takes the SFT model further using preference-based training:

- **Reward design** — a hand-written scoring rubric, `0.7 * groundedness + 0.3 * conciseness`, that judges whether an answer is actually supported by the passage and isn't padded with fluff.
- **Preference-data curation** — for each question, builds a "chosen" answer (the correct one) and a "rejected" answer (a confident-sounding but wrong answer borrowed from a *different* policy topic — simulating the specific failure mode a policy assistant can't afford: hallucination/topic cross-contamination). Every pair is checked against the reward rubric before being kept, so bad labels get filtered out automatically.
- **RLHF via DPO** — runs TRL's `DPOTrainer` on those preference pairs, which nudges the model toward the "chosen" style without needing a separately-trained reward model. Warm-starts from the SFT adapter when available.

Verified end-to-end on a free Colab T4: training loss dropped 0.617 → 0.402 → 0.346 over 3 epochs. Includes a fix for a real GPU-compatibility bug (the fused log-probability kernel needs compute capability 8.0+, which the free T4 doesn't have; the notebook patches it to use `trl`'s own plain-PyTorch fallback).

## Caveat

Fine-tuning (SFT or RLHF) shapes a model's *style and preference*, not its access to facts. Neither notebook gives the model a way to look up the real hospital policy document, so a deployed version should pair the final policy with retrieval (RAG) over the actual policy documents rather than relying on fine-tuning alone.
