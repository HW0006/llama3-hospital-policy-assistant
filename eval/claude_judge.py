"""Grade every answer in eval_set.jsonl with Claude as the judge.

Created by Han Yu (Heidi) Wang · Dec 5, 2026 · MIT License

Usage:
  pip install anthropic
  export ANTHROPIC_API_KEY=...        # your own key; never commit it
  python eval/claude_judge.py         # writes eval/judge_results.jsonl
Optional: ANTHROPIC_MODEL (default below), --limit N to test on a few rows first.
"""
import json, os, re, sys, pathlib, argparse
import anthropic

ROOT = pathlib.Path(__file__).resolve().parent
RUBRIC = (ROOT / "rubric.md").read_text()
MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5-5")

def judge(client, row):
    msg = (f"{RUBRIC}\n\nPOLICY PASSAGE:\n{row['passage']}\n\n"
           f"QUESTION:\n{row['question']}\n\nANSWER:\n{row['answer']}")
    resp = client.messages.create(model=MODEL, max_tokens=300,
                                  messages=[{"role": "user", "content": msg}])
    text = resp.content[0].text
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return {"error": "no JSON", "raw": text}
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return {"error": "bad JSON", "raw": text}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    rows = [json.loads(l) for l in (ROOT / "eval_set.jsonl").read_text().splitlines() if l]
    if args.limit:
        rows = rows[:args.limit]
    client = anthropic.Anthropic()
    out = []
    for r in rows:
        res = judge(client, r)
        out.append({"id": r["id"], **res})
        print(r["id"], res.get("pass"), res.get("reason", res.get("error")))
    (ROOT / "judge_results.jsonl").write_text("\n".join(json.dumps(o) for o in out) + "\n")

if __name__ == "__main__":
    main()
