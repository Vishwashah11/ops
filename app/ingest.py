"""Step 1 - Ingest: load documents, split them into chunks, embed the chunks, store them in ChromaDB.

Run it with:  python -m app.ingest
"""
import hashlib
import re
import time
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from pypdf import PdfReader

from app import config


# ---------- 1. Load ----------
def load_text(path: Path) -> str:
    """Return the plain text of a .md, .txt or .pdf file."""
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(str(path))
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    return path.read_text(encoding="utf-8")


# ---------- 2. Chunk ----------
def split_sections(text: str) -> list[tuple[str, str]]:
    """Split a markdown document at its headings. Returns (heading, body) pairs.
    A heading includes the headings above it ("Sick Time > Overview"), because long documents repeat
    names like "Overview". The document title (a single #) is left out: chunk_document adds it."""
    sections, heading, lines, parents, in_code = [], "", [], {}, False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
        if not in_code and re.match(r"^#{1,6} ", line):     # a heading line starts a new section
            if "".join(lines).strip():
                sections.append((heading, "\n".join(lines).strip()))
            level, name = len(line) - len(line.lstrip("#")), line.lstrip("#").strip()
            parents = {n: h for n, h in parents.items() if n < level} | {level: name}
            heading, lines = " > ".join(h for n, h in parents.items() if n > 1 or n == level), []
        else:
            lines.append(line)
    if "".join(lines).strip():
        sections.append((heading, "\n".join(lines).strip()))
    return sections


def pack(lines: list[str], size: int, overlap: int) -> list[str]:
    """Pack whole lines into chunks of at most `size` characters.
    The last line of a chunk is repeated at the start of the next one (if it is short enough),
    so a fact sitting on a chunk boundary can still be found in one piece."""
    chunks, current = [], []
    for line in lines:
        if len(line) > size:                         # one very long line: cut it by characters
            step = size - overlap
            pieces = [line[i:i + size] for i in range(0, len(line), step)]
        else:
            pieces = [line]
        for piece in pieces:
            if current and len("\n".join(current + [piece])) > size:
                chunks.append("\n".join(current))
                carry = current[-1] if len(current[-1]) <= min(overlap, size - len(piece) - 1) else ""
                current = [carry] if carry else []
            current.append(piece)
    if current:
        chunks.append("\n".join(current))
    return chunks


def chunk_document(text: str, title: str,
                   size: int = config.CHUNK_SIZE, overlap: int = config.CHUNK_OVERLAP) -> list[dict]:
    """Turn one document into chunks. Each chunk starts with its document title and section heading,
    so a chunk like '21 days' still says WHAT it is about when it is retrieved on its own."""
    chunks = []
    for heading, body in split_sections(text):
        header = f"{title} > {heading}" if heading else title
        lines = [l for l in body.splitlines() if l.strip()]
        for part in pack(lines, size - len(header) - 1, overlap):
            chunks.append({"section": heading, "text": f"{header}\n{part}"})
    return chunks


# ---------- 3 + 4. Embed and store ----------
def get_embeddings():
    """The model that turns text into vectors. Swapped for a fake one in the tests."""
    from langchain_google_genai import GoogleGenerativeAIEmbeddings
    return GoogleGenerativeAIEmbeddings(model=config.EMBED_MODEL, google_api_key=config.GOOGLE_API_KEY)


def get_store(embeddings=None) -> Chroma:
    """Open (or create) the persistent Chroma collection. Cosine distance: 0 = same meaning."""
    return Chroma(
        collection_name=config.COLLECTION,
        embedding_function=embeddings or get_embeddings(),
        persist_directory=str(config.CHROMA_DIR),
        collection_metadata={"hnsw:space": "cosine"},
    )


def chunk_id(source: str, index: int) -> str:
    """Same file + same position -> same id, so re-ingesting overwrites instead of duplicating."""
    return hashlib.sha256(source.encode()).hexdigest()[:12] + f"-{index}"


BATCH = 40   # chunks embedded per request


def _add_with_retry(store: Chroma, docs: list[Document], ids: list[str], waits=(20, 40, 60)) -> None:
    """The free Gemini tier limits requests per minute, and a long document can reach that limit."""
    for wait in (*waits, None):
        try:
            store.add_documents(docs, ids=ids)
            return
        except Exception as err:
            if wait is None or not re.search(r"\b429\b|RESOURCE_EXHAUSTED", str(err)):
                raise
            print(f"Rate limit reached, waiting {wait} seconds", flush=True)
            time.sleep(wait)


def ingest_file(path: Path, store: Chroma) -> int:
    """Ingest one file and return its number of chunks. An unchanged file is skipped, which saves API
    calls. Chunks left over from a longer old version are deleted."""
    text = load_text(path)
    title = text.splitlines()[0].lstrip("#").strip() if text.strip() else path.stem
    chunks = chunk_document(text, title)
    docs = {chunk_id(path.name, i): Document(page_content=c["text"], metadata={
                "source": path.name, "section": c["section"], "model": config.EMBED_MODEL})
            for i, c in enumerate(chunks)}
    old = store.get(where={"source": path.name})
    before = {i: (text, meta.get("model")) for i, text, meta in zip(old["ids"], old["documents"], old["metadatas"])}
    if before == {i: (d.page_content, d.metadata["model"]) for i, d in docs.items()}:
        return len(docs)
    ids = list(docs)
    for start in range(0, len(ids), BATCH):
        batch = ids[start:start + BATCH]
        _add_with_retry(store, [docs[i] for i in batch], batch)
    if stale := [i for i in before if i not in docs]:
        store.delete(ids=stale)
    return len(docs)


def ingest_folder(folder: Path = config.DOCS_DIR, store: Chroma | None = None) -> dict[str, int]:
    store = store or get_store()
    if not folder.exists():
        raise SystemExit(f"{folder} does not exist. For GitLab, run this first: python -m app.fetch_gitlab")
    counts = {}
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() in {".md", ".txt", ".pdf"}:
            counts[path.name] = ingest_file(path, store)
            print(f"{path.name}: {counts[path.name]} chunks", flush=True)
    return counts


if __name__ == "__main__":
    ingest_folder()
