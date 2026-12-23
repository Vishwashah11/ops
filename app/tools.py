"""Steps 2 and 3 - the tools the agent can call.

A tool is a normal Python function plus a description. The LLM never runs code itself:
it only reads each tool's name, docstring and argument types, and replies "call X with these
arguments". LangChain then runs the function and hands the result back to the LLM.
So the docstrings below are instructions to the model - write them carefully.
"""
import sqlite3
from datetime import datetime, timezone
from typing import Literal

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from app import approvals, config

_store = None  # the Chroma store, opened on first use (tests replace it with a fake one)


def set_store(store) -> None:
    global _store
    _store = store


def get_store():
    global _store
    if _store is None:
        from app.ingest import get_store as open_store
        _store = open_store()
    return _store


# ---------------- Step 2: the RAG tool ----------------
@tool
def search_docs(query: str, run_config: RunnableConfig) -> str:
    """Search Northwind Logistics' internal documents (IT policy, leave policy, customer refund
    policy, on-call runbook). Use it for ANY question about company rules, policies or procedures.
    Returns numbered passages with their source. If it returns NO_RELEVANT_DOCUMENTS, the answer
    is not in the documents."""
    # run_config is filled in by LangChain and hidden from the model. The web page uses it to limit
    # the search to the document the user selected, so the model cannot widen it.
    source = run_config.get("configurable", {}).get("source")
    only = {"filter": {"source": source}} if source else {}
    results = get_store().similarity_search_with_score(query, k=config.TOP_K, **only)
    # Lower distance = closer meaning. Drop passages that are too far from the question.
    kept = [(doc, dist) for doc, dist in results if dist <= config.MAX_DISTANCE]
    if not kept:
        return "NO_RELEVANT_DOCUMENTS"
    lines = []
    for i, (doc, dist) in enumerate(kept, start=1):
        src = f"{doc.metadata['source']} > {doc.metadata.get('section', '')}"
        lines.append(f"[{i}] (source: {src}; distance {dist:.2f})\n{doc.page_content}")
    return "\n\n".join(lines)


# ---------------- Step 3: action tools ----------------
def _db() -> sqlite3.Connection:
    config.TICKETS_DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(config.TICKETS_DB)
    conn.execute("""CREATE TABLE IF NOT EXISTS tickets (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        title TEXT NOT NULL, description TEXT NOT NULL,
        category TEXT NOT NULL, priority TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'open', created_at TEXT NOT NULL)""")
    return conn


@tool
def create_ticket(title: str, description: str,
                  category: Literal["it", "network", "hr", "refund", "other"],
                  priority: Literal["low", "medium", "high"]) -> str:
    """Create a support ticket. Use it ONLY when the user asks to raise, open or log a ticket or
    request, or reports a problem that needs someone to act (broken laptop, VPN down, refund claim).
    Do not use it for plain questions."""
    with _db() as conn:
        cur = conn.execute(
            "INSERT INTO tickets (title, description, category, priority, created_at) VALUES (?,?,?,?,?)",
            (title, description, category, priority, datetime.now(timezone.utc).isoformat()))
        ticket_id = f"TCK-{cur.lastrowid:04d}"
    return f"Created ticket {ticket_id} (category={category}, priority={priority})."


@tool
def get_ticket_status(ticket_id: str) -> str:
    """Look up the status of an existing ticket by its id, for example TCK-0003."""
    try:
        number = int(ticket_id.upper().replace("TCK-", ""))
    except ValueError:
        return f"'{ticket_id}' is not a valid ticket id. Ticket ids look like TCK-0003."
    with _db() as conn:
        row = conn.execute("SELECT title, status, priority FROM tickets WHERE id = ?", (number,)).fetchone()
    if row is None:
        return f"No ticket found with id {ticket_id}."
    return f"{ticket_id}: '{row[0]}' is {row[1]} (priority {row[2]})."


@tool
def send_alert(severity: Literal["SEV-1", "SEV-2", "SEV-3"], message: str, reason: str = "") -> str:
    """Prepare an alert for the incident channel. A person must approve it before it is sent. Use it
    ONLY for a live production incident (a system is down or broken for customers) or when the user
    explicitly asks to alert or notify the team. Pick the severity from the on-call runbook, and put
    the runbook rule you used, with its source file, in reason."""
    alert_id = approvals.draft_alert(severity, message, reason)
    return (f"PENDING APPROVAL: alert {alert_id} [{severity}] is drafted but NOT sent. "
            f"A person must approve it first. Tell the user this and give them the alert id.")


ALL_TOOLS = [search_docs, create_ticket, get_ticket_status, send_alert]
