import os, json, openai
from typing import Dict, Any, List
from pathlib import Path
from dotenv import load_dotenv

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt

from openai import OpenAI
from retriever import ingest, search
from tools import get_summary_by_title

# Load .env
ENV_PATH = Path(__file__).resolve().parent / ".env"
load_dotenv(ENV_PATH, override=True)

console = Console()

# Optional politeness filter
BLOCKLIST = {"idiot", "stupid", "dumb", "hate", "kill"}

SYSTEM_PROMPT = (
    "You are Smart Librarian. You receive a user request and a list of candidate "
    "books from a local knowledge base. "
    "1) Prefer to pick exactly ONE title from the candidates if a good match exists.\n"
    "2) ONLY if none fits well, you may recommend a different book not in the list; "
    "in that case DO NOT call any tool—just explain briefly why it fits.\n"
    "If you pick a candidate title, you MUST call the tool get_summary_by_title with the exact title."
)

def contains_inappropriate_language(text: str) -> bool:
    tokens = {t.strip('.,!?').lower() for t in text.split()}
    return any(b in tokens for b in BLOCKLIST)

def build_context_block(hits: List[Dict[str, Any]]) -> str:
    lines = []
    for h in hits:
        title = h["metadata"]["title"]
        lines.append(f"### {title}\n{h['document']}")
    return "\n\n".join(lines)

def run_chat():
    # 1) Ingest RAG data (idempotent)
    n = ingest()
    console.print(Panel.fit(f"Ingested/updated [bold]{n}[/] book summaries into Chroma.", title="Setup"))

    # 2) OpenAI client & model
    client = OpenAI()
    model  = os.getenv("SMART_LIBRARIAN_MODEL", "gpt-4o-mini")
    offline = not bool(os.getenv("OPENAI_API_KEY"))

    # 3) The tool contract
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

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    while True:
        user_q = Prompt.ask("[bold green]Ask for a recommendation[/] (or 'quit')").strip()

        if user_q.lower() in {"quit", "exit"}:
            console.print("Goodbye!")
            break

        if not user_q:  # <-- guard empty input
            console.print("[yellow]Please type something (or 'quit').[/]")
            continue

        if contains_inappropriate_language(user_q):
            console.print("[yellow]Let's keep it respectful. Try rephrasing your request.[/]")
            continue

        # Retrieve top candidates
        hits = search(user_q, top_k=3)
        context = build_context_block(hits)

        # Ask GPT to pick one from candidates, or an external title if none fits
        messages.append({"role": "user", "content": user_q})
        messages.append({
            "role": "system",
            "content": "Candidate books from the local library:\n\n" + context
        })

        try:
            if offline:
                # Local dev without API → choose top retrieved
                raise openai.RateLimitError("Offline mode: no API key/billing.")

            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                tools=tools,
                tool_choice="auto",
                max_tokens=220,
            )

            choice = resp.choices[0]
            tool_calls = getattr(choice.message, "tool_calls", None)

            if tool_calls:
                # The model selected a title from our library; call the tool
                for tc in tool_calls:
                    if tc.function.name == "get_summary_by_title":
                        args  = json.loads(tc.function.arguments or "{}")
                        title = args.get("title", "").strip()
                        full  = get_summary_by_title(title)

                        console.print(Panel.fit(
                            f"[bold]Recommendation:[/] {title}\n\n[italic]{full}[/]",
                            title="Smart Librarian"
                        ))
                        continue  # prevent printing assistant text as well
            else:
                # No tool call → model recommended something external; show the assistant text
                text = choice.message.content or "[i]No recommendation produced.[/i]"
                console.print(Panel.fit(text, title="Smart Librarian (external suggestion)"))

        except openai.RateLimitError:
            # Offline fallback: pick top retrieved in our library
            if hits:
                title = hits[0]["metadata"]["title"]
                full  = get_summary_by_title(title)
                console.print(Panel.fit(
                    f"[bold]Recommendation (offline fallback):[/] {title}\n\n[italic]{full}[/]",
                    title="Smart Librarian"
                ))
                continue
            else:
                console.print("[red]Offline fallback: no retrieval results.[/]")
                continue

if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY"):
        console.print("[yellow]No OPENAI_API_KEY found. Running in offline fallback mode (chat disabled).[/]")
    run_chat()
