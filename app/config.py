"""All settings in one place. Values come from the .env file (see .env.example)."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent

# --- Models (Gemini API) ---
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
CHAT_MODEL = os.getenv("CHAT_MODEL", "gemini-3.5-flash-lite")
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")

# --- Documents and vector store ---
DOCS_DIR = ROOT / "data" / "docs"
UPLOADS_DIR = ROOT / "data" / "uploads"   # documents added from the web page
CHROMA_DIR = ROOT / "data" / "chroma"
COLLECTION = "company_docs"
MAX_UPLOAD_BYTES = 5_000_000
CHUNK_SIZE = 600      # max characters per chunk
CHUNK_OVERLAP = 100   # characters repeated between neighbouring chunks

# --- Retrieval ---
TOP_K = 4                 # chunks returned per search
MAX_DISTANCE = 0.32       # calibrated from raw + rewritten query distances (n01 0.307-0.315; u01-u04 rewritten 0.326-0.439)

# --- Action tools ---
TICKETS_DB = ROOT / "data" / "tickets.db"
ALERT_WEBHOOK_URL = os.getenv("ALERT_WEBHOOK_URL", "")   # e.g. a Discord webhook; empty = dry run
OUTBOX_FILE = ROOT / "logs" / "alerts_outbox.jsonl"      # where dry-run alerts are written

# --- Logs ---
RUN_LOG = ROOT / "logs" / "runs.jsonl"
