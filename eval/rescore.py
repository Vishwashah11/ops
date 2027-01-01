"""Score saved results again with the current scorer. No API calls, and the saved files are not changed.

  python -m eval.rescore

Use it after changing score_case, to separate "the agent changed" from "the scorer changed"."""
import json

from app import config
from eval.run_eval import got_no_answer, score_case

for path in sorted(config.RESULTS_DIR.glob("*.json")):
    rows = json.loads(path.read_text(encoding="utf-8"))["cases"]
    new = [score_case(row, row) for row in rows]    # each saved row holds both the case and the result
    refuse = [i for i, row in enumerate(rows) if row["type"] == "refuse"]
    print(f"{path.stem}: overall {sum(r['passed'] for r in rows)} -> {sum(n['passed'] for n in new)} of {len(rows)}"
          f" | refusals {sum(rows[i]['passed'] for i in refuse)} -> {sum(new[i]['passed'] for i in refuse)}"
          f" of {len(refuse)}")
    lost = [row["id"] for row in rows if got_no_answer(row)]
    if lost:
        print(f"    no answer received, so not a fair score: {lost}")
    for row, n in zip(rows, new):
        if row["passed"] != n["passed"]:
            print(f"    {row['id']}: {'PASS' if n['passed'] else 'FAIL'} now | {row['answer'][:110]!r}")
