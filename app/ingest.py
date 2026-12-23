"""Step 1 - Ingest: load documents, split them into chunks, embed the chunks, store them in ChromaDB.

Run it with:  python -m app.ingest
"""
import hashlib
import re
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
    """Split a markdown document at its headings. Returns (heading, body) pairs."""
    sections, heading, lines = [], "", []
    for line in text.splitlines():
        if re.match(r"^#{1,6} ", line):            # a heading line starts a new section
            if "".join(lines).strip():
                sections.append((heading, "\n".join(lines).strip()))
            heading, lines = line.lstrip("#").strip(), []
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
                carry = current[-1] if len(current[-1]) <= overlap else ""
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


def ingest_file(path: Path, store: Chroma) -> int:
    """Ingest one file. Old chunks of the same file are deleted first, so a shorter new version
    leaves no stale chunks behind. Returns the number of chunks stored."""
    text = load_text(path)
    title = text.splitlines()[0].lstrip("#").strip() if text.strip() else path.stem
    chunks = chunk_document(text, title)
    store.delete(where={"source": path.name})        # remove the previous version of this file
    if not chunks:
        return 0
    docs = [Document(page_content=c["text"], metadata={"source": path.name, "section": c["section"]})
            for c in chunks]
    store.add_documents(docs, ids=[chunk_id(path.name, i) for i in range(len(docs))])
    return len(docs)


def ingest_folder(folder: Path = config.DOCS_DIR, store: Chroma | None = None) -> dict[str, int]:
    store = store or get_store()
    counts = {}
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() in {".md", ".txt", ".pdf"}:
            counts[path.name] = ingest_file(path, store)
    return counts


if __name__ == "__main__":
    for name, n in ingest_folder().items():
        print(f"{name}: {n} chunks")
