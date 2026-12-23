"""Calibrate MAX_DISTANCE. For every eval question, print the distance of the closest chunk.

  python -m eval.check_distances

Answerable questions should sit LOW, unanswerable ones HIGH. Pick a MAX_DISTANCE in app/config.py
that falls in the gap between the two groups (if there is no clean gap, that is a finding too)."""
import json
from pathlib import Path

from app.tools import get_store

cases = json.loads((Path(__file__).parent / "cases.json").read_text(encoding="utf-8"))
store = get_store()
rows = []
for case in cases:
    doc, dist = store.similarity_search_with_score(case["message"], k=1)[0]
    rows.append((dist, case["type"], case["id"], doc.metadata["source"]))
for dist, kind, cid, src in sorted(rows):
    flag = "  <-- should NOT be found" if kind == "refuse" else ""
    print(f"{dist:.3f}  {cid:4s} {kind:9s} {src}{flag}")
