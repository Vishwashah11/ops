"""Calibrate max_distance (app/companies.py). For every question, print the distance of the closest chunk.

  python -m eval.check_distances

Answerable questions should sit LOW, unanswerable ones HIGH. Pick a max_distance that falls in the gap
between the two groups (if there is no clean gap, that is a finding too). GitLab has a separate
calibration.json, so its cut-off is not tuned on the questions it is scored on."""
import json

from app import config
from app.tools import get_store

path = config.EVAL_DIR / "calibration.json"
if not path.exists():
    path = config.EVAL_DIR / "cases.json"
store = get_store()
rows = []
for case in json.loads(path.read_text(encoding="utf-8")):
    found = store.similarity_search_with_score(case["message"], k=1)
    if not found:
        raise SystemExit("The search index is empty. Run this first: python -m app.ingest")
    doc, dist = found[0]
    rows.append((dist, case["type"], case["id"], f"{doc.metadata['source']} > {doc.metadata['section']}"))
for dist, kind, cid, src in sorted(rows):
    flag = "  <-- should NOT be found" if kind == "refuse" else ""
    print(f"{dist:.3f}  {cid:4s} {kind:9s} {src}{flag}")
