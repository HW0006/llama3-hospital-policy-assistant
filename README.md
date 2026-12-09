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

## Stage 3 — Claude-as-judge evaluation (v2) · added Dec 5, 2026

The 0.7/0.3 rubric above is a simple word-overlap heuristic. Stage 3 tests whether an
LLM judge with a written rubric agrees with human judgment better than the heuristic does.

- `eval/rubric.md` — the judge rubric: grounded, correct, safe, concise (1–5 each); PASS only if grounded, correct and safe are all ≥ 4.
- `eval/build_eval_set.py` — builds 102 test answers from the 34 policy questions: the gold answer, a confident off-topic answer, and a padded answer.
- `eval/human_labels.csv` — I label each answer pass/fail by hand. This is the ground truth.
- `eval/claude_judge.py` — Claude grades every answer with the rubric.
- `eval/agreement.py` — accuracy and Cohen's kappa between my labels and (a) the old heuristic, (b) the Claude judge, plus every disagreement so I can improve the rubric.
- `eval/quality_gate.py` + `.github/workflows/eval-gate.yml` — a release gate that fails if gold answers drop below 90% pass or any off-topic answer passes.

Run: `python eval/build_eval_set.py` → label `human_labels.csv` → `python eval/claude_judge.py` → `python eval/agreement.py`.

## References / 參考資料

This project fine-tunes an existing open model with existing open-source tools. Thank you to everyone listed here.
本專案使用現有的開源模型與工具進行微調。感謝以下每一位作者與團隊。

- **Base model:** Qwen Team, Alibaba Cloud (2024). *Qwen2.5* (`Qwen/Qwen2.5-0.5B-Instruct`). https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct
- **LoRA:** Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang and Weizhu Chen (2022). *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR. https://arxiv.org/abs/2106.09685
- **DPO:** Rafael Rafailov, Archit Sharma, Eric Mitchell, Stefano Ermon, Christopher D. Manning and Chelsea Finn (2023). *Direct Preference Optimization: Your Language Model is Secretly a Reward Model.* NeurIPS. https://arxiv.org/abs/2305.18290
- **Libraries:** Hugging Face Transformers (Thomas Wolf et al., 2020, https://github.com/huggingface/transformers), PEFT (https://github.com/huggingface/peft) and TRL (https://github.com/huggingface/trl), all by Hugging Face.
- **Judge model:** Claude, by Anthropic.
- **Agreement statistic:** Jacob Cohen (1960). *A coefficient of agreement for nominal scales.* Educational and Psychological Measurement, 20(1), 37–46.
- **Guidance used to write the Q&A pairs:** U.S. Centers for Disease Control and Prevention (CDC), including STEADI fall prevention and sepsis materials, and the World Health Organization (WHO) hand hygiene guidance.

## Acknowledgements / 致謝

Built by Han Yu (Heidi) Wang in partnership with Claude (Anthropic).
由王涵宇與 Claude（Anthropic）共同打造。

## License

MIT © 2026 Han Yu (Heidi) Wang. First published Nov 26, 2026; Stage 3 added Dec 5, 2026.
