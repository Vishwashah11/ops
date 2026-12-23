"""Step 6 - Evaluation. Runs every case in cases.json through the agent and scores it.

  python -m eval.run_eval --prompt v1 --label baseline
  python -m eval.run_eval --prompt v2 --label after_fix
  python -m eval.run_eval --prompt v3 --label approval

A case passes only if BOTH are true:
  - tools:  the agent called exactly the expected set of tools (and the expected key arguments)
  - answer: the answer contains every expected keyword, or, for "refuse" cases, says it couldn't find it
"""
import argparse
import json
import re
import time
from pathlib import Path

from app import config

HERE = Path(__file__).resolve().parent

# Ways of saying "the documents don't answer this". The first version was a short list of exact phrases
# and marked correct refusals such as "I was unable to find..." as failures.
# "The company does not cover gyms" must NOT match: that is an invented answer, not a refusal.
REFUSAL_PATTERNS = [
    r"\b(couldn't|could not|unable to|didn't|did not|can't|cannot) (\w+ ){0,2}(find|locate)\b",
    r"\bno (mention|information|record|documentation)\b",
    r"\bnot (mentioned|in the company documents)\b",
    r"\b(don't|do not) have (any )?information\b",
    r"\b(documents?|documentation|records|runbook|policy|policies)\b[^.]{0,40}"
    r"\b(don't|do not|doesn't|does not) (list|mention|contain|specify|say)\b",
]


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\u2019", "'")).lower()


def is_refusal(answer: str) -> bool:
    return any(re.search(p, normalize(answer)) for p in REFUSAL_PATTERNS)


def contains(answer: str, keyword: str) -> bool:
    """Keyword match that respects numbers: "2" is found in "2 days" but not in "21 days"."""
    word = normalize(keyword)
    end = r"(?!\d)" if word[-1].isdigit() else ""
    return re.search(r"(?<!\w)" + re.escape(word) + end, normalize(answer)) is not None


def score_case(case: dict, result: dict) -> dict:
    called = [c["name"] for c in result["tool_calls"]]
    tools_ok = sorted(set(called)) == sorted(case["expect_tools"])
    reasons = [] if tools_ok else [f"tools: expected {case['expect_tools']}, got {called}"]

    for tool_name, expected in case.get("expect_args", {}).items():
        calls = [c for c in result["tool_calls"] if c["name"] == tool_name]
        for key, value in expected.items():
            if not any(str(c["args"].get(key, "")).lower() == value.lower() for c in calls):
                tools_ok = False
                got = [c["args"].get(key) for c in calls]
                reasons.append(f"args: expected {tool_name}.{key}={value}, got {got}")

    answer = result["answer"]
    if case["type"] == "refuse":
        answer_ok = is_refusal(answer)
        if not answer_ok:
            reasons.append("answer: should have said it couldn't find it")
    else:
        missing = [k for k in case.get("must_contain", []) if not contains(answer, k)]
        answer_ok = not missing
        if missing:
            reasons.append(f"answer: missing {missing}")

    return {"tools_ok": tools_ok, "answer_ok": answer_ok, "passed": tools_ok and answer_ok,
            "reasons": reasons}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default="v3", choices=["v1", "v2", "v3"])
    parser.add_argument("--label", default="run")
    parser.add_argument("--sleep", type=float, default=4.0, help="pause between cases (free-tier rate limits)")
    args = parser.parse_args()

    # The evaluation must never touch real tickets or post to a real channel.
    config.TICKETS_DB = HERE / "eval_tickets.db"
    config.ALERT_WEBHOOK_URL = ""
    config.OUTBOX_FILE = HERE / "eval_alerts_outbox.jsonl"

    from app.agent import build_agent, run_agent
    agent = build_agent(args.prompt)
    cases = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))

    rows = []
    for case in cases:
        try:
            result = run_agent(case["message"], agent=agent)
            verdict = score_case(case, result)
        except Exception as err:
            result = {"answer": "", "tool_calls": [], "latency_s": 0}
            verdict = {"tools_ok": False, "answer_ok": False, "passed": False, "reasons": [f"error: {err}"]}
        rows.append({**case, **result, **verdict})
        print(f"{'PASS' if verdict['passed'] else 'FAIL'}  {case['id']}  {'; '.join(verdict['reasons'])}")
        time.sleep(args.sleep)

    def rate(items):
        return f"{sum(r['passed'] for r in items)}/{len(items)}"

    print(f"\nPrompt {args.prompt}: overall {rate(rows)}")
    for kind in ["answer", "refuse", "action", "combo", "no_action"]:
        group = [r for r in rows if r["type"] == kind]
        print(f"  {kind:10s} {rate(group)}")
    print(f"  correct tool choice: {sum(r['tools_ok'] for r in rows)}/{len(rows)}")

    out = HERE / f"results_{args.label}.json"
    out.write_text(json.dumps({"prompt": args.prompt, "model": config.CHAT_MODEL,
                               "max_distance": config.MAX_DISTANCE, "cases": rows},
                              indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {out.name}")


if __name__ == "__main__":
    main()
