"""Download the GitLab handbook pages listed in gitlab_pages.json and turn them into clean text.

  python -m app.fetch_gitlab

The pages are GitLab's, so this repository holds only the list of links, not copies of the text. The list
is fixed to one version (a commit) of the handbook, so everybody who runs this gets the same documents."""
import html
import json
import re

import httpx

from app import config

RAW = "https://gitlab.com/gitlab-com/content-sites/handbook/-/raw/{commit}/content/handbook/{path}"
MANIFEST = json.loads((config.ROOT / "app" / "gitlab_pages.json").read_text(encoding="utf-8"))


def page_url(path: str) -> str:
    """The address of the page on the public handbook site."""
    return "https://handbook.gitlab.com/handbook/" + re.sub(r"(_index)?\.md$", "", path).rstrip("/") + "/"


def page_urls() -> dict[str, str]:
    return {name: page_url(path) for name, path in MANIFEST["pages"].items()}


def _cells(row: str) -> list[str]:
    return [c.strip() for c in re.split(r"(?<!\\)\|", row.strip().strip("|"))]


def flatten_tables(lines: list[str]) -> list[str]:
    """Write each table cell as 'row name | column: value'. A long table is cut into several passages, and
    without this a passage could hold a description but not say which severity it describes."""
    out, header = [], None
    for i, line in enumerate(lines):
        if not line.lstrip().startswith("|"):
            header = None
            out.append(line)
        elif re.fullmatch(r"[\s|:-]+", line):                                    # the |---|---| line
            continue
        elif header is None and i + 1 < len(lines) and re.fullmatch(r"\s*\|[\s|:-]+", lines[i + 1]):
            header = _cells(line)
        elif header is None:
            out.append(line)
        else:
            first, *rest = _cells(line)
            out += [f"{first} | {name}: {value}" for name, value in zip(header[1:], rest) if value] or [first]
    return out


def clean(text: str, fallback_title: str) -> str:
    """Handbook source -> plain markdown whose first line is the title."""
    title = fallback_title
    front = re.match(r"---\n(.*?)\n---\n", text, re.DOTALL)
    if front:
        text = text[front.end():]
        found = re.search(r"^title:\s*(.+)$", front[1], re.MULTILINE)
        title = found[1].strip().strip("\"'") if found else title
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    text = re.sub(r"\{\{([<%]).*?[>%]\}\}", "", text, flags=re.DOTALL)           # Hugo layout tags
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)                             # images
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)                         # links -> their text
    text = re.sub(r"<br\s*/?>", " ", text)
    text = re.sub(r"</?[a-zA-Z][^>\n]*>", "", text)                              # other HTML tags
    text = re.sub(r"(?m)^(#{1,6} .*?)\s*\{#[^}]*\}\s*$", r"\1", text)            # heading anchors
    lines = flatten_tables(html.unescape(text).splitlines())
    body = re.sub(r"\n{3,}", "\n\n", "\n".join(l.rstrip() for l in lines)).strip()
    return f"# {title}\n\n{body}\n"


def main() -> None:
    config.GITLAB_DOCS_DIR.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=30) as client:
        for name, path in MANIFEST["pages"].items():
            response = client.get(RAW.format(commit=MANIFEST["commit"], path=path))
            response.raise_for_status()
            text = clean(response.text, fallback_title=name.removesuffix(".md"))
            (config.GITLAB_DOCS_DIR / name).write_text(text, encoding="utf-8")
            print(f"{name}: {len(text):,} characters from {page_url(path)}")


if __name__ == "__main__":
    main()
