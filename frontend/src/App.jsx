// frontend/src/App.jsx
import { useEffect, useRef, useState } from "react";
import { health, ingest, recommend } from "./api";

function Bubble({ role, text, footer }) {
  return (
    <div>
      <div className={`msg ${role === "user" ? "user" : "bot"}`}>{text}</div>
      {footer ? <div className="meta">{footer}</div> : null}
    </div>
  );
}

export default function App() {
  const [ready, setReady] = useState(false);
  const [offline, setOffline] = useState(false);
  const [model, setModel] = useState("");
  const [q, setQ] = useState("");
  const [loading, setLoading] = useState(false);
  const [history, setHistory] = useState([]);
  const [lastCandidates, setLastCandidates] = useState([]);
  const chatRef = useRef(null);

  useEffect(() => {
    (async () => {
      try {
        const h = await health();
        setReady(true);
        setOffline(Boolean(h.offline));
        setModel(h.model || "");
      } catch {
        setReady(false);
      }
    })();
  }, []);

  useEffect(() => {
    chatRef.current?.scrollTo({ top: chatRef.current.scrollHeight, behavior: "smooth" });
  }, [history]);

  async function onIngest() {
    setLoading(true);
    try {
      const res = await ingest();
      setHistory(h => [...h, { role: "assistant", text: `Re-ingested ${res.ingested} summaries into Chroma.` }]);
    } catch {
      setHistory(h => [...h, { role: "assistant", text: "Ingest failed. Is the backend running?" }]);
    } finally {
      setLoading(false);
    }
  }

  async function onSend() {
    const text = q.trim();
    if (!text) return;
    setHistory(h => [...h, { role: "user", text }]);
    setQ("");
    setLoading(true);
    setLastCandidates([]);

    try {
      const res = await recommend(text);
      setLastCandidates(res.candidates || []);

      let out = "";
      let footer = "";
      if (res.source === "tool") {
        out = `Recommendation: ${res.title}\n\n${res.summary || ""}`;
        footer = `source: local • model: ${model} • CoAI`;
      } else if (res.source === "external") {
        out = res.message || "No recommendation produced.";
        footer = `source: external (no local match) • model: ${model} • CoAI`;
      } else {
        out = `Recommendation (offline): ${res.title}\n\n${res.summary || ""}`;
        footer = `source: offline fallback • CoAI`;
      }

      setHistory(h => [...h, { role: "assistant", text: out, footer }]);
    } catch {
      setHistory(h => [...h, { role: "assistant", text: "Request failed. Is the backend running?" }]);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="container">
      <div className="card">
        <h1>🤖 CoAI</h1>
        <div className="small">
          {ready ? `Backend OK • Model: ${model || "n/a"}${offline ? " • OFFLINE" : ""}` : "Backend not reachable"}
        </div>

        <div className="row" style={{ marginTop: 12 }}>
          <input
            type="text"
            placeholder="e.g., a book about courage and friendship"
            value={q}
            onChange={(e) => setQ(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && onSend()}
          />
          <button disabled={loading || !ready} onClick={onSend}>
            {loading ? "Thinking…" : "Send"}
          </button>
          <button disabled={loading || !ready} onClick={onIngest}>Re-ingest</button>
        </div>

        {lastCandidates.length > 0 && (
          <div className="chips">
            {lastCandidates.map((c, i) => <div className="chip" key={i}>{c}</div>)}
          </div>
        )}

        <div ref={chatRef} className="chat">
          {history.map((m, i) => (
            <Bubble key={i} role={m.role === "user" ? "user" : "bot"} text={m.text} footer={m.footer} />
          ))}
        </div>
      </div>
    </div>
  );
}
