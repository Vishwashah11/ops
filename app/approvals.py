"""Human approval for risky actions. The agent can only DRAFT an alert; a person decides if it goes out.

The agent has no tool that approves or sends anything. Sending happens in approve(), which only the
API calls, so no prompt (or malicious text inside a document) can skip the approval step.

Status: pending -> sending -> sent | failed      or      pending -> rejected
"""
import json
import re
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

import httpx

from app import config

COLUMNS = ["id", "status", "severity", "message", "reason", "final_severity", "final_message",
           "decided_by", "decided_at", "result", "created_at"]


class NotFound(Exception):
    pass


class AlreadyDecided(Exception):
    pass


class CannotSend(Exception):
    """Nothing was sent. The text is shown to people, so it must never contain the webhook URL."""


DISCORD_WEBHOOK = r"https://(\w+\.)?discord(app)?\.com/api/(v\d+/)?webhooks/\d+/[\w-]+"
DISCORD_LIMIT = 2000    # characters in one message


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _connect() -> sqlite3.Connection:
    config.TICKETS_DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(config.TICKETS_DB)
    # severity/message = what the agent drafted; final_* = what the person approved.
    conn.execute("""CREATE TABLE IF NOT EXISTS alerts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        status TEXT NOT NULL DEFAULT 'pending',
        severity TEXT NOT NULL, message TEXT NOT NULL, reason TEXT NOT NULL,
        final_severity TEXT, final_message TEXT,
        decided_by TEXT, decided_at TEXT, result TEXT, created_at TEXT NOT NULL)""")
    return conn


def _execute(sql: str, params: tuple) -> sqlite3.Cursor:
    with closing(_connect()) as conn, conn:   # commit, then close
        return conn.execute(sql, params)


def format_id(number: int) -> str:
    return f"ALR-{number:04d}"


def draft_alert(severity: str, message: str, reason: str = "") -> str:
    """Store a pending alert and return its id. Nothing is sent."""
    cur = _execute("INSERT INTO alerts (severity, message, reason, created_at) VALUES (?,?,?,?)",
                   (severity, message, reason, _now()))
    return format_id(cur.lastrowid)


def list_alerts(status: str | None = None) -> list[dict]:
    sql, params = f"SELECT {', '.join(COLUMNS)} FROM alerts", ()
    if status:
        sql, params = sql + " WHERE status = ?", (status,)
    with closing(_connect()) as conn:
        rows = conn.execute(sql + " ORDER BY id DESC", params).fetchall()
    return [{**dict(zip(COLUMNS, row)), "id": format_id(row[0])} for row in rows]


def get_alert(number: int) -> dict:
    for alert in list_alerts():
        if alert["id"] == format_id(number):
            return alert
    raise NotFound(f"No alert found with id {format_id(number)}.")


def _deliver(severity: str, message: str) -> str:
    # The JSON shape Discord expects. Empty "parse": text such as @everyone is shown but notifies nobody.
    payload = {"content": f"[{severity}] {message}", "allowed_mentions": {"parse": []}}
    if len(payload["content"]) > DISCORD_LIMIT:
        raise CannotSend(f"the message is too long for Discord (limit {DISCORD_LIMIT} characters)")
    if not config.ALERT_WEBHOOK_URL:                     # no webhook set: dry run, write to a file
        config.OUTBOX_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(config.OUTBOX_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps({"time": _now(), **payload}) + "\n")
        return "dry run (no webhook configured): written to the outbox file"
    if not re.fullmatch(DISCORD_WEBHOOK, config.ALERT_WEBHOOK_URL):
        raise CannotSend("ALERT_WEBHOOK_URL in .env is not a Discord webhook link")
    # wait=true: without it, Discord reports no error when it fails to save the message.
    httpx.post(config.ALERT_WEBHOOK_URL, params={"wait": "true"}, json=payload, timeout=10).raise_for_status()
    return "delivered to the incident channel"


def approve(number: int, decided_by: str, severity: str | None = None, message: str | None = None) -> dict:
    """Send the alert, with the person's edits if any. A failed alert may be approved again."""
    alert = get_alert(number)
    final = (severity or alert["severity"], message or alert["message"])
    # Claim the alert in ONE statement: if two people click approve together, only one update matches.
    claimed = _execute(
        "UPDATE alerts SET status='sending', final_severity=?, final_message=?, decided_by=?, decided_at=? "
        "WHERE id=? AND status IN ('pending','failed')", (*final, decided_by, _now(), number)).rowcount
    if not claimed:
        raise AlreadyDecided(f"{alert['id']} is already {get_alert(number)['status']}.")
    try:
        status, result = "sent", _deliver(*final)
    except CannotSend as err:
        status, result = "failed", f"not sent: {err}."
    except (httpx.HTTPError, httpx.InvalidURL, OSError) as err:
        # The error text can contain the secret webhook URL, so store only its type.
        code = f" (HTTP {err.response.status_code})" if isinstance(err, httpx.HTTPStatusError) else ""
        status, result = "failed", (f"delivery failed: {type(err).__name__}{code}. "
                                    "Check the channel before approving again.")
    _execute("UPDATE alerts SET status=?, result=? WHERE id=?", (status, result, number))
    return get_alert(number)


def reject(number: int, decided_by: str) -> dict:
    alert = get_alert(number)
    changed = _execute("UPDATE alerts SET status='rejected', decided_by=?, decided_at=? "
                       "WHERE id=? AND status IN ('pending','failed')", (decided_by, _now(), number)).rowcount
    if not changed:
        raise AlreadyDecided(f"{alert['id']} is already {get_alert(number)['status']}.")
    return get_alert(number)
