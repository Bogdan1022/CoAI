import json
from pathlib import Path

# Absolute path to our summaries file
DATA_PATH = Path(__file__).resolve().parent / "data" / "book_summaries.json"

def _load_summaries() -> dict:
    # utf-8-sig handles BOM on Windows
    with open(DATA_PATH, "r", encoding="utf-8-sig") as f:
        return json.load(f)

BOOK_SUMMARIES = _load_summaries()

def get_summary_by_title(title: str) -> str:
    """
    Tool function: returns the full curated summary for an exact book title.
    The LLM calls this ONLY when it picked a title that exists in our dataset.
    """
    return BOOK_SUMMARIES.get(
        title,
        "Sorry, I don't have a full curated summary for that title yet."
    )
