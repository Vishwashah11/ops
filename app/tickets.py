"""Where tickets are stored: a GitHub repository if one is set up in .env, otherwise a local database.

If GitHub fails, the ticket is NOT quietly saved locally instead: the user would think the team can see
it. The agent gets a plain error message and passes it on."""
import re
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

import httpx

from app import config

API = "https://api.github.com"
LABEL = "ops-agent"      # marks the issues this agent created


class TicketError(Exception):
    """The message is safe to show: it never contains the token."""


def uses_github() -> bool:
    return bool(config.GITHUB_TOKEN or config.GITHUB_REPO)


# ---------- GitHub ----------
def _github(method: str, path: str = "", **kwargs):
    repo = config.GITHUB_REPO
    if not config.GITHUB_TOKEN or not repo:
        raise TicketError("GitHub is only half set up. Both TICKETS_GITHUB_TOKEN and TICKETS_GITHUB_REPO "
                          "are needed in .env.")
    if not re.fullmatch(r"[A-Za-z0-9-]+/[\w.-]+", repo):
        raise TicketError("TICKETS_GITHUB_REPO must look like your-username/ops-agent-demo.")
    unsure = " The ticket may or may not exist, so check the repository before trying again." if method == "POST" else ""
    try:
        r = httpx.request(method, f"{API}/repos/{repo}/issues{path}", timeout=15, headers={
            "Authorization": f"Bearer {config.GITHUB_TOKEN}", "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28"}, **kwargs)
    except (httpx.ConnectError, httpx.ConnectTimeout) as err:
        raise TicketError("GitHub could not be reached.") from err
    except httpx.HTTPError as err:
        raise TicketError("GitHub did not answer properly." + unsure) from err
    # GitHub also uses 403 for "too many requests", and says so in these headers.
    if r.status_code == 429 or r.status_code == 403 and (
            "retry-after" in r.headers or r.headers.get("x-ratelimit-remaining") == "0"):
        raise TicketError("GitHub is receiving too many requests. Try again later.")
    problem = {401: "GitHub refused the token. It may be wrong or expired.",
               403: "The GitHub token is not allowed to do this. It needs the Issues permission, read and write.",
               404: "GitHub found no such ticket or repository, or the token has no access to it.",
               410: "Issues are turned off in this GitHub repository, or the ticket was deleted."}.get(r.status_code)
    if problem:
        raise TicketError(problem)
    if r.status_code >= 500:
        raise TicketError(f"GitHub had an internal error (HTTP {r.status_code})." + unsure)
    if not r.is_success:
        raise TicketError(f"GitHub refused the request (HTTP {r.status_code}).")
    try:
        return r.json()
    except ValueError as err:
        raise TicketError("GitHub did not answer properly." + unsure) from err


def _from_issue(issue: dict) -> dict:
    labels = dict(l["name"].split(": ", 1) for l in issue.get("labels", []) if ": " in l["name"])
    return {"id": f"#{issue['number']}", "title": issue["title"], "category": labels.get("category", "not set"),
            "priority": labels.get("priority", "not set"), "status": issue["state"],
            "created_at": issue["created_at"], "url": issue["html_url"]}


# ---------- local database ----------
COLUMNS = ["id", "title", "category", "priority", "status", "created_at"]


def _connect() -> sqlite3.Connection:
    config.TICKETS_DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(config.TICKETS_DB)
    conn.execute("""CREATE TABLE IF NOT EXISTS tickets (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        title TEXT NOT NULL, description TEXT NOT NULL,
        category TEXT NOT NULL, priority TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'open', created_at TEXT NOT NULL)""")
    return conn


def _from_row(row) -> dict:
    return {**dict(zip(COLUMNS, row)), "id": f"TCK-{row[0]:04d}", "url": None}


# ---------- used by the agent's tools and the API ----------
def create(title: str, description: str, category: str, priority: str) -> dict:
    if uses_github():
        # In a code block, text such as "@someone" is only shown. Otherwise GitHub could notify that person.
        shown = description.replace("```", "'''")
        return _from_issue(_github("POST", json={
            "title": " ".join(title.split())[:255],
            "body": f"```text\n{shown}\n```\n\nCreated by the ops agent.",
            "labels": [LABEL, f"category: {category}", f"priority: {priority}"]}))
    with closing(_connect()) as conn, conn:
        number = conn.execute(
            "INSERT INTO tickets (title, description, category, priority, created_at) VALUES (?,?,?,?,?)",
            (title, description, category, priority, datetime.now(timezone.utc).isoformat())).lastrowid
    return get(number)


def get(number: int) -> dict:
    if uses_github():
        return _from_issue(_github("GET", f"/{number}"))
    with closing(_connect()) as conn:
        row = conn.execute(f"SELECT {', '.join(COLUMNS)} FROM tickets WHERE id = ?", (number,)).fetchone()
    if row is None:
        raise TicketError(f"No ticket found with id TCK-{number:04d}.")
    return _from_row(row)


def list_all() -> list[dict]:
    """Newest first. From GitHub: the latest 50 issues that this agent created."""
    if uses_github():
        return [_from_issue(i) for i in _github("GET", params={"labels": LABEL, "per_page": 50})]
    with closing(_connect()) as conn:
        rows = conn.execute(f"SELECT {', '.join(COLUMNS)} FROM tickets ORDER BY id DESC").fetchall()
    return [_from_row(r) for r in rows]
