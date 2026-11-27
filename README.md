# Hospital policy assistant — SFT + RLHF/DPO

A two-stage fine-tuning project for a hospital "policy assistant": a small LLM that answers staff questions about hospital protocols (fall prevention, hand hygiene, sepsis recognition, SBAR handoff, CLABSI prevention, pressure-injury prevention), grounded in passages built from real public guidance (CDC, WHO, AHRQ).

Both notebooks fine-tune `Qwen/Qwen2.5-0.5B-Instruct` with LoRA on a free Colab T4 GPU.

## [`sft/finetune_llama3_qa.ipynb`](sft/finetune_llama3_qa.ipynb)

Supervised fine-tuning on 34 passage/question/answer triples, teaching the model to answer questions using only the given passage.

## [`rlhf/dpo_healthcare_qa.ipynb`](rlhf/dpo_healthcare_qa.ipynb)

Builds on the SFT model with a reward-design and RLHF step:

- **Reward design** — an explicit rubric (`0.7 * groundedness + 0.3 * conciseness`) for scoring a candidate answer against its source passage.
- **Preference-data curation** — synthetic chosen/rejected pairs (correct answer vs. a confident-sounding answer pulled from the *wrong* policy topic, simulating hallucination), automatically filtered by the reward rubric before training.
- **RLHF via DPO** — `TRL`'s `DPOTrainer`, warm-starting from the SFT adapter when available.

Verified end-to-end on a free Colab T4: training loss dropped 0.617 → 0.402 → 0.346 over 3 epochs. Includes a fix for a T4/`trl` compatibility bug (the fused log-probability kernel needs compute capability 8.0+; the notebook patches it to use `trl`'s own plain-PyTorch fallback).

## Caveat

Fine-tuning (SFT or RLHF) shapes a model's *style and preference*, not its access to facts. Neither notebook gives the model a way to look up the real hospital policy document, so a deployed version should pair the final policy with retrieval (RAG) over the actual policy documents rather than relying on fine-tuning alone.
