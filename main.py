# main.py (FastAPI backend)
import os, json, openai
from pathlib import Path
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from openai import OpenAI
from retriever import ingest, search
from tools import get_summary_by_title

# Load env
ENV_PATH = Path(__file__).resolve().parent / ".env"
load_dotenv(ENV_PATH, override=True)

MODEL = os.getenv("SMART_LIBRARIAN_MODEL", "gpt-4o-mini")
OFFLINE = not bool(os.getenv("OPENAI_API_KEY"))

# ----- FastAPI app -----
app = FastAPI(title="Smart Librarian API", version="1.0.0")

# CORS for local React dev
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models
class RecommendRequest(BaseModel):
    query: str

class RecommendResponse(BaseModel):
    candidates: List[str]
    source: str                    # "tool" | "external" | "offline"
    title: Optional[str] = None
    summary: Optional[str] = None  # curated summary when source="tool"
    message: Optional[str] = None  # model text when source="external"

# Helpers
def build_context_block(hits: List[Dict[str, Any]]) -> str:
    lines = []
    for h in hits:
        title = h["metadata"]["title"]
        lines.append(f"### {title}\n{h['document']}")
    return "\n\n".join(lines)

SYSTEM_PROMPT = (
    "You are Smart Librarian. You receive a user request and a list of candidate "
    "books from a local knowledge base. "
    "1) Prefer to pick exactly ONE title from the candidates if a good match exists.\n"
    "2) ONLY if none fits well, you may recommend a different book not in the list; "
    "in that case DO NOT call any tool—just explain briefly why it fits.\n"
    "If you pick a candidate title, you MUST call the tool get_summary_by_title with the exact title."
)

# ----- Endpoints -----
@app.get("/health")
def health():
    return {"status": "ok", "offline": OFFLINE, "model": MODEL}

@app.post("/ingest")
def api_ingest():
    n = ingest()
    return {"ingested": n}

@app.post("/recommend", response_model=RecommendResponse)
def recommend(req: RecommendRequest):
    q = (req.query or "").strip()
    if not q:
        raise HTTPException(status_code=400, detail="Query must not be empty.")

    # Retrieve
    hits = search(q, top_k=3)
    candidates = [h["metadata"]["title"] for h in hits]
    context = build_context_block(hits)

    # Offline/dev fallback (no API key)
    if OFFLINE:
        if hits:
            title = hits[0]["metadata"]["title"]
            full  = get_summary_by_title(title)
            return RecommendResponse(
                candidates=candidates, source="offline", title=title, summary=full
            )
        return RecommendResponse(candidates=candidates, source="offline", message="No candidates retrieved.")

    # Online: call OpenAI
    client = OpenAI()
    tools = [{
        "type": "function",
        "function": {
            "name": "get_summary_by_title",
            "description": "Return the full curated summary for an exact book title from the local library.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "Exact book title chosen for the user"}
                },
                "required": ["title"]
            }
        }
    }]

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": q},
        {"role": "system", "content": "Candidate books from the local library:\n\n" + context},
    ]

    try:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=tools,
            tool_choice="auto",
            max_tokens=220,
        )
        choice = resp.choices[0]
        tool_calls = getattr(choice.message, "tool_calls", None)

        if tool_calls:
            for tc in tool_calls:
                if tc.function.name == "get_summary_by_title":
                    args  = json.loads(tc.function.arguments or "{}")
                    title = (args.get("title") or "").strip()
                    full  = get_summary_by_title(title)
                    return RecommendResponse(
                        candidates=candidates, source="tool", title=title, summary=full
                    )
        # External suggestion
        text = choice.message.content or "No recommendation produced."
        return RecommendResponse(candidates=candidates, source="external", message=text)

    except openai.RateLimitError:
        # Graceful fallback
        if hits:
            title = hits[0]["metadata"]["title"]
            full  = get_summary_by_title(title)
            return RecommendResponse(
                candidates=candidates, source="offline", title=title, summary=full
            )
        return RecommendResponse(candidates=candidates, source="offline", message="No candidates retrieved.")
