"""Tests for the GitLab handbook pages and for longer documents. Nothing goes over the network."""
import json
import os
import subprocess
import sys

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

from app import config
from app.fetch_gitlab import MANIFEST, clean, page_url
from app.ingest import chunk_document, get_store, ingest_file

# ---------- handbook pages ----------
def test_handbook_page_is_cleaned():
    source = ('---\ntitle: "Laptops"\ntags: [x]\n---\n{{% alert color="warning" %}}\nRead [this](/a/).\n{{% /alert %}}\n'
              '<!-- hidden -->\n### Repairs {#fix}\n\n![photo](/x.png)\n| Level | Impact | Example |\n|---|---|---|\n'
              '| S1 | All users | Site<br>down |\n| S2 | Some | Slow |\n')
    text = clean(source, "fallback")
    assert text.startswith("# Laptops\n") and "Read this." in text and "### Repairs\n" in text
    assert "S1 | Impact: All users\nS1 | Example: Site down\nS2 | Impact: Some" in text
    assert not any(x in text for x in ("{{", "hidden", "photo", "tags", "/a/"))


def test_page_links():
    assert page_url("finance/travel/_index.md") == "https://handbook.gitlab.com/handbook/finance/travel/"
    assert page_url("finance/expenses.md") == "https://handbook.gitlab.com/handbook/finance/expenses/"
    assert len(MANIFEST["commit"]) == 40


# ---------- longer documents ----------
def test_sections_name_their_parents_and_skip_code_comments():
    text = "# Time off\n\n## Sick time\nA\n### Overview\nB\n```\n# not a heading\n```\n## Volunteering\n### Overview\nC"
    chunks = chunk_document(text, "Time off")
    assert [c["section"] for c in chunks] == ["Sick time", "Sick time > Overview", "Volunteering > Overview"]
    assert "# not a heading" in chunks[1]["text"]


def test_unchanged_file_is_skipped_and_stale_chunks_go(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CHROMA_DIR", tmp_path / "chroma")
    store, path = get_store(DeterministicFakeEmbedding(size=8)), tmp_path / "a.md"
    path.write_text("# T\n\n## One\nfirst\n\n## Two\nsecond", encoding="utf-8")
    assert ingest_file(path, store) == 2
    add, calls = store.add_documents, []
    monkeypatch.setattr(type(store), "add_documents", lambda self, docs, ids: calls.append(ids) or add(docs, ids=ids))
    assert ingest_file(path, store) == 2 and calls == []
    path.write_text("# T\n\n## One\nchanged", encoding="utf-8")
    assert ingest_file(path, store) == 1 and len(calls) == 1
    assert store.get()["documents"] == ["T > One\nchanged"]


def test_rate_limit_waits_and_other_errors_do_not():
    from app.ingest import _add_with_retry

    class Store:
        def __init__(self, *errors):
            self.errors, self.calls = list(errors), 0

        def add_documents(self, docs, ids):
            self.calls += 1
            if self.errors:
                raise self.errors.pop(0)
    limited, broken = Store(RuntimeError("429 RESOURCE_EXHAUSTED")), Store(RuntimeError("bad key"))
    _add_with_retry(limited, [], [], waits=(0,))
    assert limited.calls == 2
    with pytest.raises(RuntimeError):
        _add_with_retry(broken, [], [], waits=(0,))
    assert broken.calls == 1


def test_gitlab_company_uses_its_own_files_and_severities():
    code = ("import json; from app import config, tools, api; "
            "print(json.dumps([str(config.CHROMA_DIR), tools.send_alert.args['severity']['enum'], api.company()['notice']]))")
    env = {**os.environ, "COMPANY": "gitlab"}
    out = subprocess.run([sys.executable, "-c", code], cwd=config.ROOT, env=env, capture_output=True, text=True, timeout=110)
    folder, severities, notice = json.loads(out.stdout.splitlines()[-1])
    assert "gitlab" in folder and severities == ["S1", "S2", "S3", "S4"] and "Not affiliated" in notice
