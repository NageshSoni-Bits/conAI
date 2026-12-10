"""Conversation state and its SQLite persistence (L1-L3). Owner: Member 4.

The state is what lets a follow-up like "what about job applicants?" be
understood: it keeps the last resolved query, the policy aspect being asked
about (retention, consent, ...), the subject terms, the active document scope
and the clauses cited last turn. It is read at the start of every turn and
written at the end, and survives restarts because it lives in SQLite.
"""
from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class ConversationState:
    session_id: str
    turn_count: int = 0
    history: list[dict] = field(default_factory=list)   # [{"role": "user"|"assistant", "text": ...}]
    last_query: str = ""          # fully resolved query used for retrieval last turn
    last_aspect: str = ""         # e.g. "retention"
    last_subject: list[str] = field(default_factory=list)  # e.g. ["cctv", "footage"]
    doc_scope: list[str] | None = None
    scope_label: str = "all notices"
    last_citations: list[str] = field(default_factory=list)

    def add(self, role: str, text: str, window: int) -> None:
        self.history.append({"role": role, "text": text})
        self.history = self.history[-2 * window:]

    def history_text(self, n: int = 4) -> str:
        return "\n".join(f"{t['role']}: {t['text'][:200]}" for t in self.history[-n:])

    def reset_topic(self) -> None:
        self.last_query, self.last_aspect, self.last_subject = "", "", []
        self.doc_scope, self.scope_label, self.last_citations = None, "all notices", []

    def snapshot(self) -> dict:
        d = asdict(self)
        d.pop("history")
        return d


class SessionStore:
    def __init__(self, db_path: Path):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS sessions(
                session_id TEXT PRIMARY KEY, state_json TEXT NOT NULL, updated_at REAL NOT NULL);
            CREATE TABLE IF NOT EXISTS turns(
                session_id TEXT, turn_no INTEGER, user_text TEXT, intent TEXT, resolved_query TEXT,
                citations TEXT, answer TEXT, latency_ms REAL, created_at REAL,
                PRIMARY KEY(session_id, turn_no));
        """)

    def load(self, session_id: str) -> ConversationState:
        row = self.conn.execute("SELECT state_json FROM sessions WHERE session_id=?", (session_id,)).fetchone()
        if not row:
            return ConversationState(session_id)
        return ConversationState(**json.loads(row[0]))

    def save(self, state: ConversationState) -> None:
        self.conn.execute("INSERT OR REPLACE INTO sessions VALUES (?,?,?)",
                          (state.session_id, json.dumps(asdict(state)), time.time()))
        self.conn.commit()

    def log_turn(self, state: ConversationState, user_text: str, intent: str, resolved: str,
                 citations: list[str], answer: str, latency_ms: float) -> None:
        self.conn.execute("INSERT OR REPLACE INTO turns VALUES (?,?,?,?,?,?,?,?,?)",
                          (state.session_id, state.turn_count, user_text, intent, resolved,
                           json.dumps(citations), answer, latency_ms, time.time()))
        self.conn.commit()

    def delete(self, session_id: str) -> None:
        self.conn.execute("DELETE FROM sessions WHERE session_id=?", (session_id,))
        self.conn.execute("DELETE FROM turns WHERE session_id=?", (session_id,))
        self.conn.commit()
