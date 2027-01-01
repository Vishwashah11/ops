"""Step 5 - the API. Start it with:  uvicorn app.api:app --reload
Then open http://127.0.0.1:8000 for the web page, or /docs to try every endpoint."""
import json
import logging
import re
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from app import approvals, config, tickets, tools
from app.agent import build_agent, run_agent, stream_agent
from app.fetch_gitlab import page_urls
from app.ingest import ingest_file, ingest_folder, load_text

log = logging.getLogger("ops_agent")
_agent = None  # built once, then reused


@asynccontextmanager
async def lifespan(_app):
    """Load the slow libraries at startup, so the first visitor does not wait for them."""
    global _agent
    try:
        tools.get_store()
        _agent = _agent or build_agent()
    except Exception:   # e.g. no API key yet: start anyway, requests will report the problem
        log.exception("warm-up failed")
    yield


app = FastAPI(title="Ops Assistant Agent", lifespan=lifespan)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)


class StreamRequest(ChatRequest):
    source: str | None = None      # answer from this document only


class ChatResponse(BaseModel):
    run_id: str
    answer: str
    tool_calls: list[dict]
    latency_s: float


class Approval(BaseModel):
    decided_by: str = Field(..., min_length=1, max_length=100)
    severity: tools.Severity | None = None         # optional edits
    message: str | None = Field(None, min_length=1, max_length=1500)


class Rejection(BaseModel):
    decided_by: str = Field(..., min_length=1, max_length=100)


def _write_run_log(record: dict) -> None:
    """One JSON line per request: what was asked, which tools ran with which arguments, the answer."""
    config.RUN_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(config.RUN_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


@app.get("/company")
def company():
    """What the web page needs to know about the company in use."""
    return {key: config.COMPANY[key] for key in ("name", "notice", "severities", "examples")} | {
        "tickets": "GitHub" if tickets.uses_github() else "local database"}


@app.get("/health")
def health():
    return {"status": "ok", "chat_model": config.CHAT_MODEL,
            "stored_chunks": tools.get_store()._collection.count()}


@app.post("/ingest")
def ingest():
    return {"chunks_per_file": ingest_folder(store=tools.get_store())}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    global _agent
    _agent = _agent or build_agent()
    run_id = uuid.uuid4().hex[:8]
    try:
        result = run_agent(req.message, agent=_agent)
    except Exception as err:   # e.g. invalid API key, rate limit, network error
        log.exception("run %s failed", run_id)
        _write_run_log({"run_id": run_id, "time": datetime.now(timezone.utc).isoformat(),
                        "message": req.message, "error": str(err)})
        raise HTTPException(status_code=502, detail=f"The model call failed: {err}") from err
    _write_run_log({"run_id": run_id, "time": datetime.now(timezone.utc).isoformat(),
                    "message": req.message, **result})
    return ChatResponse(run_id=run_id, answer=result["answer"],
                        tool_calls=result["tool_calls"], latency_s=result["latency_s"])


@app.post("/chat/stream")
def chat_stream(req: StreamRequest):
    """Like /chat, but sends one JSON line per agent step as it happens."""
    global _agent
    if req.source:
        _find_document(req.source)      # 404 before the stream starts
    _agent = _agent or build_agent()
    run_id = uuid.uuid4().hex[:8]

    def steps():
        record = {"run_id": run_id, "time": datetime.now(timezone.utc).isoformat(),
                  "message": req.message, "source": req.source, "tool_calls": [], "tool_outputs": []}
        try:
            for event in stream_agent(req.message, _agent, req.source):
                if event["type"] == "tool_call":
                    record["tool_calls"].append({"name": event["name"], "args": event["args"]})
                elif event["type"] == "tool_result":
                    record["tool_outputs"].append(event["output"])
                else:
                    record.update(answer=event["answer"], latency_s=event["latency_s"])
                yield json.dumps(event, ensure_ascii=False) + "\n"
        except Exception as err:   # the full error goes to the log, not to the browser
            log.exception("run %s failed", run_id)
            record["error"] = str(err)
            yield json.dumps({"type": "error", "message": "The model call failed. Check the API key and "
                              f"rate limit, then try again. Details are in the server log (run {run_id})."}) + "\n"
        _write_run_log(record)
    return StreamingResponse(steps(), media_type="application/x-ndjson")


# ---------- documents ----------
def _find_document(name: str):
    """Match against the files that exist, so a name can never point outside the two folders."""
    for folder in (config.DOCS_DIR, config.UPLOADS_DIR):
        for path in folder.iterdir() if folder.exists() else []:
            if path.name == name and path.suffix.lower() in {".md", ".txt", ".pdf"}:
                return path
    raise HTTPException(status_code=404, detail=f"No document named {name}.")


@app.get("/documents")
def list_documents():
    urls = page_urls() if config.IS_GITLAB else {}
    return [{"name": p.name, "uploaded": folder == config.UPLOADS_DIR,
             "url": urls.get(p.name) if folder == config.DOCS_DIR else None}
            for folder in (config.DOCS_DIR, config.UPLOADS_DIR) if folder.exists()
            for p in sorted(folder.iterdir()) if p.suffix.lower() in {".md", ".txt", ".pdf"}]


@app.get("/documents/{name}")
def read_document(name: str):
    return {"name": name, "text": load_text(_find_document(name))}


@app.put("/documents/{name}")
async def upload_document(name: str, request: Request):
    """The request body is the file itself. Saves it, then chunks and embeds it."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 ._-]{0,99}\.(md|txt|pdf)", name, re.IGNORECASE):
        raise HTTPException(status_code=422, detail="Use a .md, .txt or .pdf file with a simple file name.")
    if any(d["name"].lower() == name.lower() for d in list_documents()):
        raise HTTPException(status_code=409, detail=f"{name} already exists. Rename the file and try again.")
    body = b""
    async for part in request.stream():
        body += part
        if len(body) > config.MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="The file is larger than 5 MB.")
    return await run_in_threadpool(_store_upload, name, body)


def _store_upload(name: str, body: bytes) -> dict:
    config.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    path = config.UPLOADS_DIR / name
    path.write_bytes(body)
    try:
        chunks = ingest_file(path, tools.get_store())
    except Exception as err:
        path.unlink()
        log.exception("could not add %s", name)
        raise HTTPException(status_code=422, detail=f"{name} could not be read or embedded.") from err
    if not chunks:
        path.unlink()
        raise HTTPException(status_code=422, detail=f"{name} has no readable text. Scanned PDFs are not supported.")
    return {"name": name, "chunks": chunks}


@app.delete("/documents/{name}")
def delete_document(name: str):
    path = _find_document(name)
    if path.parent != config.UPLOADS_DIR:
        raise HTTPException(status_code=403, detail="The sample documents cannot be deleted here.")
    tools.get_store().delete(where={"source": path.name})
    path.unlink()
    return {"deleted": name}


# ---------- web page and evaluation results ----------
@app.get("/", include_in_schema=False)
def web_page():
    return FileResponse(config.ROOT / "app" / "static" / "index.html")


@app.get("/evaluation")
def evaluation():
    """The saved evaluation runs, scored with the current scorer."""
    from eval.run_eval import got_no_answer, score_case
    runs = []
    order = ["baseline", "after_fix", "fix2", "approval", "honest_failures"]     # oldest first; other labels go last
    paths = {p.stem: p for p in config.RESULTS_DIR.glob("*.json")}
    for label in sorted(paths, key=lambda x: (order.index(x) if x in order else len(order), x)):
        path = paths[label]
        data = json.loads(path.read_text(encoding="utf-8"))
        cases = [{"id": c["id"], "type": c["type"], "message": c["message"], "answer": c["answer"],
                  **score_case(c, c), "no_answer": got_no_answer(c)} for c in data["cases"]]
        runs.append({"label": label, "prompt": data["prompt"],
                     "model": data["model"], "cases": cases})
    return runs


@app.get("/tickets")
def list_tickets():
    try:
        return tickets.list_all()
    except tickets.TicketError as err:
        raise HTTPException(status_code=502, detail=str(err)) from err


# ---------- alerts waiting for a person ----------
def _decide(action, *args) -> dict:
    try:
        return action(*args)
    except approvals.NotFound as err:
        raise HTTPException(status_code=404, detail=str(err)) from err
    except approvals.AlreadyDecided as err:
        raise HTTPException(status_code=409, detail=str(err)) from err


@app.get("/alerts")
def list_alerts(status: Literal["pending", "sending", "sent", "failed", "rejected"] | None = None):
    return approvals.list_alerts(status)


@app.post("/alerts/{number}/approve")
def approve_alert(number: int, body: Approval):
    """Send alert ALR-000<number>, optionally with an edited severity or message."""
    alert = _decide(approvals.approve, number, body.decided_by, body.severity, body.message)
    if alert["status"] == "failed":
        raise HTTPException(status_code=502, detail=alert["result"])
    return alert


@app.post("/alerts/{number}/reject")
def reject_alert(number: int, body: Rejection):
    return _decide(approvals.reject, number, body.decided_by)
