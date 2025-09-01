# retriever.py
from __future__ import annotations
from typing import List, Dict, Any
import os, json, hashlib
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions

DATA_DIR   = Path(__file__).resolve().parent / "data"
CHROMA_DIR = Path(__file__).resolve().parent / "chroma_db"
COLL_NAME  = "books"

def _load_dataset() -> Dict[str, str]:
    with open(DATA_DIR / "book_summaries.json", "r", encoding="utf-8-sig") as f:
        return json.load(f)

def _stable_id(title: str) -> str:
    return "book-" + hashlib.sha1(title.encode("utf-8")).hexdigest()[:12]

def _get_collection():
    """Use OpenAI embeddings by default to satisfy the homework."""
    provider = os.getenv("EMBEDDINGS_PROVIDER", "openai").lower()

    if provider == "local":
        ef = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
    else:
        ef = embedding_functions.OpenAIEmbeddingFunction(
            model_name="text-embedding-3-small",
            api_key=os.getenv("OPENAI_API_KEY")
        )

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        return client.get_collection(COLL_NAME, embedding_function=ef)
    except Exception:
        return client.create_collection(COLL_NAME, embedding_function=ef)

def ingest() -> int:
    data = _load_dataset()
    col  = _get_collection()
    try:
        existing = col.count()
    except Exception:
        existing = 0
    if existing and existing >= len(data):
        return existing

    ids, docs, metas = [], [], []
    for title, summary in data.items():
        ids.append(_stable_id(title))
        docs.append(summary)
        metas.append({"title": title})
    col.upsert(ids=ids, documents=docs, metadatas=metas)
    return len(ids)

def search(query: str, top_k: int = 3) -> List[Dict[str, Any]]:
    q = (query or "").strip()
    if not q:
        return []  # avoid calling embeddings with empty input

    col = _get_collection()
    res = col.query(query_texts=[q], n_results=top_k)
    
    hits: List[Dict[str, Any]] = []
    for i in range(len(res["ids"][0])):
        hits.append({
            "id":        res["ids"][0][i],
            "document":  res["documents"][0][i],
            "metadata":  res["metadatas"][0][i],
            "distance":  float(res["distances"][0][i]) if "distances" in res and res["distances"] else None
        })
    return hits
