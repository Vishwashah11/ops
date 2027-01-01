# Ops Assistant Agent

An AI agent for a company's employees. It answers questions from internal
documents with citations, raises support tickets, and drafts incident alerts. **It cannot send an
alert until a person approves it.** An evaluation script measures whether it picks the right tools,
answers correctly, and refuses when the answer is not in the documents.

It works for two companies, chosen with `COMPANY` in `.env`:
- `northwind`: a fictional logistics company with four short sample documents.
- `gitlab`: 14 real pages from GitLab's public handbook. **Uses GitLab's public handbook. Not affiliated
  with GitLab.**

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

## Folders
    app/                      the application
      agent.py                the agent loop and its instructions
      tools.py                the four tools the agent can use
      approvals.py            human approval; the only code that can send an alert
      tickets.py              saves tickets in GitHub or a local database
      ingest.py               splits documents into passages and stores them for search
      api.py, static/         the web server and the page
      companies.py, config.py settings for each company, and values from .env
      fetch_gitlab.py         downloads the handbook pages listed in gitlab_pages.json
    data/<company>/           documents, search index and local database
    eval/<company>/           test questions and saved results
    eval/*.py                 scripts that run and score the questions
    tests/                    code tests; no API key or internet needed
    demo/                     a small made-up policy to try the upload with
    logs/                     created when the app runs, not in Git

## Use real documents: GitLab's handbook
    (set COMPANY=gitlab in .env)
    python -m app.fetch_gitlab        (download the 14 pages listed in app/gitlab_pages.json)
    python -m app.ingest              (about 10 minutes on the free Gemini tier, because of its rate limit)
    uvicorn app.api:app --reload

This repository contains links to the pages, not copies of them. The list is fixed to one version of the
handbook, so the test questions keep matching the text. Every passage links back to its original page.

## Save tickets in GitHub (optional)
Tickets go to a local database unless `.env` names a GitHub repository **of your own**:
1. Create an empty **private** repository just for tickets, for example `ops-agent-demo`.
2. Profile picture > Settings > Developer settings > Personal access tokens > Fine-grained tokens > Generate new
   token. Set a short expiry date, choose "Only select repositories" with that repository, and under the
   repository permissions set Issues to "Read and write".
3. Put the token in `TICKETS_GITHUB_TOKEN` and `your-username/ops-agent-demo` in `TICKETS_GITHUB_REPO`, then
   restart.

If GitHub is down or refuses the token, the agent says so. It does not save the ticket locally instead,
because the user would think the team can see it, and it does not retry on its own, because that could create
the ticket twice.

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

### Send approved alerts to Discord (optional)
Without a webhook, approved alerts are written to `logs/alerts_outbox.jsonl`. To send them to a channel:
1. In a Discord server of your own: Server Settings > Integrations > Create Webhook. Choose the channel, then
   Copy Webhook URL.
2. Put it in `ALERT_WEBHOOK_URL` in `.env` and restart. The URL works like a password.

`@everyone` and other mentions in an alert are shown but notify nobody.

## Test and evaluate
    pytest -q                                          (no API key needed)
    python -m eval.check_distances                     (calibrate the retrieval cut-off)
    python -m eval.run_eval --prompt v1 --label baseline
    python -m eval.run_eval --prompt v2 --label after_fix
    python -m eval.run_eval --prompt v3 --label approval
    python -m eval.run_eval --prompt v4 --label honest_failures
    python -m eval.run_eval --model gemini-3.1-flash-lite --label model_3_1_flash_lite   (try another model)
    python -m eval.rescore                             (score the saved runs again, no API calls)

## Results: GitLab handbook
Evaluated on 2026-12-23, prompt v4, `gemini-3.5-flash-lite`: **22/22**, correct tools 22/22, refusals 5/5.

- The search cut-off was set with 12 separate questions (`eval/gitlab/calibration.json`), not with the 22 it is
  scored on. Answerable ones landed at `0.226`-`0.306`, unanswerable ones at `0.334`-`0.401`, so `0.32` is in
  the gap.
- Real pages needed two changes to the search. They repeat headings such as "Overview", so each passage now
  names its parent headings. They also have long tables, so each cell is stored with its row name; otherwise a
  passage could hold a description without saying which severity it describes.
- I wrote the questions after reading the pages, so they are probably easier than what real
  employees would ask. It shows the setup works, not that the agent is always right.

### Comparing models
Same 22 questions, prompt v4 and search settings, evaluated on 2026-12-31.

| Model | Score | Median time per answer |
|---|---:|---:|
| `gemini-3.5-flash-lite` (in use) | **22/22** in all 3 runs | 2.3-3.9 s |
| `gemini-3.1-flash-lite` | **21/22** in all 3 runs | 1.8-3.4 s |
| `gemini-3-flash-preview` | not finished: 17 of the 17 it answered | 7.2 s |

- `3.1-flash-lite` failed the same question each time ("After how many consecutive days off do I need special
  permission?"). It searched once, found nothing and refused. `3.5-flash-lite` tried a second search with other
  words and found the answer. Refusing is the safer mistake, but the answer was in the documents.
- `3-flash-preview` reached the free limit twice, so 5 questions have no score. Requests that got no reply are
  repeated with `--retry-errors`; wrong answers are never repeated.
- I kept `3.5-flash-lite`: best score, and it fits the free limit. The difference is one question, and the prompt
  and cut-off were tuned on this model, so this does not show it is better in general. The speeds overlap too
  much to name a faster Lite model.

## Results: Northwind sample documents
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
| `honest_failures` (v4) | n/a | **18/20** | 18/20 | 4/4 | Must report a failed action; tickets can go to GitHub |

### The mistake in my first evaluation
The first scorer showed refusals improving from 1/4 to 4/4 with the v2 prompt. That was wrong. It looked
for a few exact phrases, so it failed correct refusals such as *"I was unable to find any internal
documentation..."*. Reading the saved answers showed that v1 had refused all four correctly.

With the scorer corrected:
- v2 made refusals **consistent**, not more accurate.
- v2 also **broke** `n01` (the VPN question). v1 searched again after an empty result; v2 gave up after one
  search. Raising the cut-off fixed that case.

The saved result files keep the original scores. `python -m eval.rescore` shows both.

Remaining failures in `approval` and `honest_failures`:
- `a03`, `a04`: the agent picked the right severities (`SEV-1` and `SEV-2`), but called `search_docs` first,
  because the `send_alert` description says to use the on-call runbook. The test expects `send_alert` only.
  I left the test strict rather than loosen it to raise the score.

Limitations:
- The page has no login. Anyone who can open it can approve alerts, and the approver's name is typed, not
  verified. Run it locally, or add authentication before sharing it.
- For Northwind, the cut-off was tuned on the same 20 cases it is scored on. For either company it may be too
  strict or too loose for uploaded documents.
- The handbook pages are fixed to one version, so answers do not follow later changes to the handbook.
- A sample document deleted from `data/northwind/docs` by hand stays searchable until `data/northwind/chroma` is rebuilt.
  Documents deleted on the page are removed properly.
- If the server stops in the middle of sending, that alert stays in `sending` and needs a manual check.
- Small sets of written test cases; keyword matching checks facts/refusals rather than prose quality.
- `gemini-3.5-flash-lite` ignores the `temperature` parameter (fixed sampling defaults), so results can vary slightly across runs.
- `u04` raw question (`0.315`) sits just below `0.32`; the `v2` grounding rule acts as the second line of defence when it is not filtered by distance.
