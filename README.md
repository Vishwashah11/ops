# Ops Assistant Agent

An AI agent for a (fictional) logistics company's employees. It answers questions from internal
documents with citations, raises support tickets, and drafts incident alerts. **It cannot send an
alert until a person approves it.** An evaluation script measures whether it picks the right tools,
answers correctly, and refuses when the answer is not in the documents.

Stack: Python, LangChain (create_agent, tool calling), Gemini API (chat + embeddings), ChromaDB,
FastAPI, SQLite, pytest.

## Run it
    python -m venv .venv
    .venv\Scripts\activate            (macOS/Linux: source .venv/bin/activate)
    pip install -r requirements.txt
    copy .env.example .env            (then put your Gemini API key in .env)
    python -m app.ingest              (load documents into ChromaDB)
    uvicorn app.api:app --reload      (open http://127.0.0.1:8000)

The API reference is at http://127.0.0.1:8000/docs. The server takes a few seconds to start because it
loads the AI libraries first.

## The web page
Pick or upload a document (.md, .txt, .pdf), send a request, and watch each step: what the agent
searched for, the passages it found, the tools it used, and the cited answer. Alerts stop at an approval
box where a person can edit, approve or reject them. The evaluation results are at the bottom.
It is one HTML file with no build step: `app/static/index.html`.

## How approval works
1. The agent's `send_alert` tool only saves a draft (`pending`) with the runbook rule it used.
2. A person approves it (with edits if needed) or rejects it, on the page or through
   `POST /alerts/{number}/approve` and `/reject`. Their name and the time are recorded, and the agent's
   original draft is kept next to the final version.
3. Only `app/approvals.py` can send, and the agent has no tool that reaches it. This is enforced in code,
   not in the prompt, so an instruction hidden in a document cannot send an alert.

The tests cover this: no send before approval, no send after rejection, eight simultaneous approvals send
once, and a model that obeys a malicious document still sends nothing.

## Test and evaluate
    pytest -q                                          (no API key needed)
    python -m eval.check_distances                     (calibrate the retrieval cut-off)
    python -m eval.run_eval --prompt v1 --label baseline
    python -m eval.run_eval --prompt v2 --label after_fix
    python -m eval.run_eval --prompt v3 --label approval
    python -m eval.rescore                             (score the saved runs again, no API calls)

## Results
Model: `gemini-3.5-flash-lite` (embeddings: `gemini-embedding-001`), evaluated on 2026-12-20
(`approval`: 2026-12-23).

Distance calibration (`python -m eval.check_distances`):
- Answerable eval questions (`q01`–`q08`, `c01`–`c02`, `n01`–`n02`): `0.191`–`0.307`
- Unanswerable eval questions (`u01`–`u04`): `0.315`–`0.393`
- Rewritten agent queries for `n01` hit `0.312` (`"VPN does not connect"`) and `0.315` (`"VPN does not connect troubleshooting steps"`), while rewritten unanswerable queries hit `0.326`–`0.439`. Setting `MAX_DISTANCE = 0.32` keeps all rewritten `n01` queries while filtering out all rewritten unanswerable queries.

| Run | First scorer | Corrected scorer | Correct tools | Refusals (corrected) | What changed |
|---|---:|---:|---:|---:|---|
| `baseline` (v1) | 15/20 | **18/20** | 18/20 | 4/4 | One-sentence prompt (`MAX_DISTANCE = 0.31`) |
| `after_fix` (v2) | 17/20 | **17/20** | 18/20 | 4/4 | Rules prompt (exact refusal phrase, grounding, safety rules) |
| `fix2` (v2) | 18/20 | **18/20** | 18/20 | 4/4 | `MAX_DISTANCE` raised from `0.31` to `0.32` |
| `approval` (v3) | n/a | **18/20** | 18/20 | 4/4 | Alerts wait for approval; alert cases must also say so |

### The mistake in my first evaluation
The first scorer showed refusals improving from 1/4 to 4/4 with the v2 prompt. That was wrong. It looked
for a few exact phrases, so it failed correct refusals such as *"I was unable to find any internal
documentation..."*. Reading the saved answers showed that v1 had refused all four correctly.

With the scorer corrected:
- v2 made refusals **consistent**, not more accurate.
- v2 also **broke** `n01` (the VPN question). v1 searched again after an empty result; v2 gave up after one
  search. Raising the cut-off fixed that case.

The saved result files keep the original scores. `python -m eval.rescore` shows both.

Remaining failures in `approval`:
- `a03`, `a04`: the agent picked the right severities (`SEV-1` and `SEV-2`), but called `search_docs` first,
  because the `send_alert` description says to use the on-call runbook. The test expects `send_alert` only.
  I left the test strict rather than loosen it to raise the score.

Limitations:
- The page has no login. Anyone who can open it can approve alerts, and the approver's name is typed, not
  verified. Run it locally, or add authentication before sharing it.
- `MAX_DISTANCE` was tuned on the same 20 cases it is scored on, and only on the sample documents. It may be
  too strict or too loose for uploaded ones.
- A sample document deleted from `data/docs` by hand stays searchable until `data/chroma` is rebuilt.
  Documents deleted on the page are removed properly.
- If the server stops in the middle of sending, that alert stays in `sending` and needs a manual check.
- 20 synthetic test cases; keyword matching checks facts/refusals rather than prose quality.
- `gemini-3.5-flash-lite` ignores the `temperature` parameter (fixed sampling defaults), so results can vary slightly across runs.
- `u04` raw question (`0.315`) sits just below `0.32`; the `v2` grounding rule acts as the second line of defence when it is not filtered by distance.
