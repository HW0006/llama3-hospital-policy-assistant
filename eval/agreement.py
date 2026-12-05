"""How well does the Claude judge agree with a human (you)?

Created by Han Yu (Heidi) Wang · Dec 5, 2026 · MIT License

Compares human_labels.csv (your pass/fail, 1 or 0) with judge_results.jsonl.
Also compares the old 0.7/0.3 heuristic reward, so you can show whether the
LLM judge is closer to human judgment than the simple word-overlap rubric.
Prints accuracy, Cohen's kappa and every disagreement, so you can improve the rubric.
"""
import csv, json, re, pathlib

ROOT = pathlib.Path(__file__).resolve().parent

def heuristic(passage, answer, threshold=0.6):
    p = set(re.findall(r"[a-z0-9]+", passage.lower()))
    a = re.findall(r"[a-z0-9]+", answer.lower())
    g = sum(t in p for t in a) / len(a) if a else 0.0
    c = max(0.0, 1 - max(0, len(answer.split()) - 12) / 12)
    return (0.7 * g + 0.3 * c) >= threshold

def kappa(x, y):
    n = len(x)
    if n == 0:
        return float("nan")
    po = sum(a == b for a, b in zip(x, y)) / n
    px, py = sum(x) / n, sum(y) / n
    pe = px * py + (1 - px) * (1 - py)
    return (po - pe) / (1 - pe) if pe != 1 else 1.0

def report(name, human, pred, ids):
    acc = sum(h == p for h, p in zip(human, pred)) / len(human)
    print(f"\n{name}: n={len(human)}  accuracy={acc:.2f}  kappa={kappa(human, pred):.2f}")
    for i, h, p in zip(ids, human, pred):
        if h != p:
            print(f"  disagree {i}: human={'PASS' if h else 'FAIL'}  {name}={'PASS' if p else 'FAIL'}")

def main():
    rows = {json.loads(l)["id"]: json.loads(l) for l in (ROOT / "eval_set.jsonl").read_text().splitlines() if l}
    human = {}
    with open(ROOT / "human_labels.csv") as f:
        for r in csv.DictReader(f):
            if r["human_pass"].strip() in ("0", "1"):
                human[r["id"]] = int(r["human_pass"])
    if not human:
        raise SystemExit("Label some rows first: put 1 (pass) or 0 (fail) in human_labels.csv")
    judge = {}
    jp = ROOT / "judge_results.jsonl"
    if jp.exists():
        for l in jp.read_text().splitlines():
            o = json.loads(l)
            if "pass" in o:
                judge[o["id"]] = int(bool(o["pass"]))
    ids = [i for i in human if i in rows]
    report("heuristic_0.7/0.3", [human[i] for i in ids],
           [int(heuristic(rows[i]["passage"], rows[i]["answer"])) for i in ids], ids)
    jids = [i for i in ids if i in judge]
    if jids:
        report("claude_judge", [human[i] for i in jids], [judge[i] for i in jids], jids)
    else:
        print("\n(no judge results yet - run claude_judge.py)")

if __name__ == "__main__":
    main()
