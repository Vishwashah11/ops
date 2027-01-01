"""All settings in one place. Values come from the .env file (see .env.example)."""
import os
from pathlib import Path

from dotenv import load_dotenv

from app.companies import COMPANIES

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent

# --- Which company the agent works for ---
COMPANY_ID = os.getenv("COMPANY", "").strip().lower() or "northwind"
if COMPANY_ID not in COMPANIES:
    raise SystemExit(f"COMPANY in .env must be one of: {', '.join(COMPANIES)}")
COMPANY = COMPANIES[COMPANY_ID]
IS_GITLAB = COMPANY_ID == "gitlab"
GITLAB_DOCS_DIR = ROOT / "data" / "gitlab" / "docs"      # filled by: python -m app.fetch_gitlab
DATA_DIR = ROOT / "data" / COMPANY_ID      # each company's files stay separate
EVAL_DIR = ROOT / "eval" / COMPANY_ID
RESULTS_DIR = EVAL_DIR / "results"

# --- Models (Gemini API) ---
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
CHAT_MODEL = os.getenv("CHAT_MODEL", "gemini-3.5-flash-lite")
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")

# --- Documents and vector store ---
DOCS_DIR = DATA_DIR / "docs"
UPLOADS_DIR = DATA_DIR / "uploads"   # documents added from the web page
CHROMA_DIR = DATA_DIR / "chroma"
COLLECTION = "company_docs"
MAX_UPLOAD_BYTES = 5_000_000
CHUNK_SIZE = COMPANY["chunk_size"]   # max characters per chunk
CHUNK_OVERLAP = 100   # characters repeated between neighbouring chunks

# --- Retrieval ---
TOP_K = COMPANY["top_k"]                 # chunks returned per search
MAX_DISTANCE = COMPANY["max_distance"]   # calibrated for each company with eval/check_distances.py

# --- Action tools ---
TICKETS_DB = DATA_DIR / "tickets.db"
GITHUB_TOKEN = os.getenv("TICKETS_GITHUB_TOKEN", "").strip()   # both empty = tickets stay in TICKETS_DB
GITHUB_REPO = os.getenv("TICKETS_GITHUB_REPO", "").strip()     # your own private repository, e.g. your-username/ops-agent-demo
ALERT_WEBHOOK_URL = os.getenv("ALERT_WEBHOOK_URL", "").strip()   # e.g. a Discord webhook; empty = dry run
OUTBOX_FILE = ROOT / "logs" / "alerts_outbox.jsonl"      # where dry-run alerts are written

# --- Logs ---
RUN_LOG = ROOT / "logs" / "runs.jsonl"
