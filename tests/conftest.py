"""The tests always use the fictional company and never the real accounts in .env."""
import os

os.environ.update(COMPANY="northwind", TICKETS_GITHUB_TOKEN="", TICKETS_GITHUB_REPO="", ALERT_WEBHOOK_URL="")
