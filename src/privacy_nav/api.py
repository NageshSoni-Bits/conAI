"""Optional HTTP API (FastAPI). Owner: Member 4.

  uvicorn privacy_nav.api:app --app-dir src --port 8000
  curl -X POST localhost:8000/chat -H 'Content-Type: application/json' \
       -d '{"session_id": "demo", "message": "How long is CCTV footage kept?"}'
"""
from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .orchestrator import Navigator

app = FastAPI(title="P45 Data Privacy Policy Navigator", version="1.0.0")
_nav: Navigator | None = None


def nav() -> Navigator:
    global _nav
    if _nav is None:
        _nav = Navigator()
    return _nav


class ChatIn(BaseModel):
    session_id: str | None = Field(default=None, max_length=64)
    message: str = Field(max_length=2000)


@app.get("/health")
def health():
    n = nav()
    return {"status": "ok", **n.retriever.manifest, "generator": n.generator.name}


@app.get("/documents")
def documents():
    out = {}
    for c in nav().retriever.clauses:
        out.setdefault(c.doc_id, {"title": c.doc_title, "clauses": []})["clauses"].append(
            {"section": c.section, "title": c.section_title})
    return out


@app.post("/chat")
def chat(body: ChatIn):
    n = nav()
    sid = body.session_id or n.new_session()
    return n.handle(sid, body.message).to_dict()


@app.get("/sessions/{session_id}")
def session_state(session_id: str):
    st = nav().state(session_id)
    if st.turn_count == 0:
        raise HTTPException(404, "unknown session")
    return st.snapshot()
