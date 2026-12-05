"""Release quality gate: fail (exit 1) if the judged pass rate on gold answers
drops below a threshold, or if any off-topic answer is graded PASS.

Created by Han Yu (Heidi) Wang · Dec 5, 2026 · MIT License
"""
import json, sys, pathlib

ROOT = pathlib.Path(__file__).resolve().parent
MIN_GOLD_PASS = 0.90

def main():
    jp = ROOT / "judge_results.jsonl"
    if not jp.exists():
        print("no judge_results.jsonl yet - skipping gate"); return
    res = [json.loads(l) for l in jp.read_text().splitlines() if l]
    gold = [r for r in res if r["id"].endswith("_gold")]
    off = [r for r in res if r["id"].endswith("_off_topic")]
    gold_rate = sum(bool(r.get("pass")) for r in gold) / max(1, len(gold))
    leaked = [r["id"] for r in off if r.get("pass")]
    print(f"gold pass rate {gold_rate:.2f} (min {MIN_GOLD_PASS}); off-topic passed: {len(leaked)}")
    if gold_rate < MIN_GOLD_PASS or leaked:
        print("QUALITY GATE FAILED", leaked); sys.exit(1)
    print("QUALITY GATE PASSED")

if __name__ == "__main__":
    main()
