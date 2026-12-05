"""Build an evaluation set from the policy Q&A pairs in the DPO notebook.

Created by Han Yu (Heidi) Wang · Dec 5, 2026 · MIT License

For each question we create three candidate answers of known quality:
  - "gold":       the reference answer (should PASS)
  - "off_topic":  a confident answer taken from a different policy (should FAIL)
  - "padded":     the gold answer buried in vague filler (tests conciseness/grounding)
The intended label is only a starting hint. YOU still label every row by hand
in human_labels.csv - that human judgment is what the judge is measured against.
"""
import json, random, re, pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
NB = ROOT / "rlhf" / "dpo_healthcare_qa.ipynb"
OUT = ROOT / "eval" / "eval_set.jsonl"

def load_qa_pairs():
    nb = json.loads(NB.read_text())
    for cell in nb["cells"]:
        src = "".join(cell["source"])
        if cell["cell_type"] == "code" and "qa_pairs = [" in src:
            src = re.sub(r"^from datasets import .*$", "", src, flags=re.M)
            ns = {}
            exec(src, ns)  # the cell only defines string constants and the qa_pairs list
            return ns["qa_pairs"]
    raise SystemExit("qa_pairs cell not found")

PAD = ("Great question! Policies like this are really important for patient safety, "
       "and every unit may handle things a little differently, but generally speaking, {a}. "
       "It is always best to double-check with your charge nurse and follow your training.")

def main():
    random.seed(0)
    qa = load_qa_pairs()
    rows = []
    for i, (ctx, q, gold) in enumerate(qa):
        others = [p for p in qa if p[0] != ctx]
        wrong = random.choice(others)[2]
        for kind, ans, hint in [("gold", gold, "pass"),
                                ("off_topic", wrong, "fail"),
                                ("padded", PAD.format(a=gold), "?")]:
            rows.append({"id": f"q{i:02d}_{kind}", "passage": ctx, "question": q,
                         "answer": ans, "kind": kind, "hint": hint})
    OUT.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    labels = ROOT / "eval" / "human_labels.csv"
    if not labels.exists():
        labels.write_text("id,human_pass,notes\n" + "".join(f"{r['id']},,\n" for r in rows))
    print(f"wrote {len(rows)} rows from {len(qa)} questions -> {OUT.name}")

if __name__ == "__main__":
    main()
