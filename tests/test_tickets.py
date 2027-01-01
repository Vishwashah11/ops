"""Tests for tickets saved as GitHub issues. GitHub is replaced by a fake, so nothing uses the network."""
import httpx
import pytest

from app import config, tickets, tools

TOKEN = "secret-token-value"
ISSUE = {"number": 12, "title": "Cracked screen", "state": "open", "created_at": "2026-12-23T10:00:00Z",
         "labels": [{"name": n} for n in ("ops-agent", "category: it", "priority: high")],
         "html_url": "https://github.com/me/ops-agent-demo/issues/12"}
TICKET = {"title": "Cracked screen", "description": "It broke\n@someone ```", "category": "it", "priority": "high"}


@pytest.fixture
def github(tmp_path, monkeypatch):
    """A configured repository. Set github.reply to a response or an error; requests are kept in github.calls."""
    class Fake:
        reply, calls = httpx.Response(201, json=ISSUE), []

        def request(self, method, url, **kwargs):
            self.calls.append((method, url, kwargs))
            if isinstance(self.reply, Exception):
                raise self.reply
            return self.reply
    fake = Fake()
    fake.calls = []
    monkeypatch.setattr(config, "TICKETS_DB", tmp_path / "tickets.db")
    monkeypatch.setattr(config, "GITHUB_TOKEN", TOKEN)
    monkeypatch.setattr(config, "GITHUB_REPO", "me/ops-agent-demo")
    monkeypatch.setattr(tickets.httpx, "request", fake.request)
    return fake


# ---------- tickets as GitHub issues ----------
def test_ticket_becomes_an_issue(github):
    out = tools.create_ticket.invoke(TICKET)
    method, url, kwargs = github.calls[0]
    assert (method, url) == ("POST", "https://api.github.com/repos/me/ops-agent-demo/issues")
    assert kwargs["headers"]["Authorization"] == f"Bearer {TOKEN}"
    assert kwargs["json"]["labels"] == ["ops-agent", "category: it", "priority: high"]
    assert "```text\nIt broke\n@someone '''\n```" in kwargs["json"]["body"]    # nobody is notified
    assert "#12" in out and ISSUE["html_url"] in out and TOKEN not in out


def test_status_and_list_come_from_github(github):
    github.reply = httpx.Response(200, json={**ISSUE, "state": "closed"})
    out = tools.get_ticket_status.invoke({"ticket_id": "#12"})
    assert github.calls[0][1].endswith("/issues/12") and "is closed (priority high)" in out
    github.reply = httpx.Response(200, json=[ISSUE])
    assert tickets.list_all()[0]["status"] == "open"


@pytest.mark.parametrize("reply, expected", [
    (httpx.Response(401), "wrong or expired"),
    (httpx.Response(403), "not allowed"),
    (httpx.Response(404), "no access"),
    (httpx.Response(403, headers={"x-ratelimit-remaining": "0"}), "too many requests"),
    (httpx.Response(429), "too many requests"),
    (httpx.Response(410), "turned off"),
    (httpx.Response(302), "HTTP 302"),
    (httpx.Response(500), "may or may not exist"),
    (httpx.Response(200, text="<html>"), "may or may not exist"),
    (httpx.ReadTimeout("slow"), "may or may not exist"),
    (httpx.ConnectError("down"), "could not be reached"),
])
def test_github_failure_is_reported_and_not_hidden(github, reply, expected):
    github.reply = reply
    out = tools.create_ticket.invoke(TICKET)
    assert out.startswith("PROBLEM") and expected in out and "Created ticket" not in out
    assert TOKEN not in out and len(github.calls) == 1            # no blind retry, which could make duplicates
    assert not config.TICKETS_DB.exists()                         # and no silent local copy


@pytest.mark.parametrize("token, project, expected", [
    ("", "me/demo", "half set up"),
    (TOKEN, "", "half set up"),
    (TOKEN, "12345", "must look like"),
    (TOKEN, "me/demo/../other", "must look like"),
])
def test_bad_setup_never_calls_github(github, monkeypatch, token, project, expected):
    monkeypatch.setattr(config, "GITHUB_TOKEN", token)
    monkeypatch.setattr(config, "GITHUB_REPO", project)
    assert expected in tools.create_ticket.invoke(TICKET) and github.calls == []


def test_ticket_list_failure_is_a_502(github):
    from fastapi.testclient import TestClient
    from app import api
    github.reply = httpx.Response(401)
    r = TestClient(api.app).get("/tickets")
    assert r.status_code == 502 and TOKEN not in r.text
