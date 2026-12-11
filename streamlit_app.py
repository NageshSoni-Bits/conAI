"""Streamlit chat UI for the P45 Data Privacy Policy Navigator.

  streamlit run streamlit_app.py

A thin front end over the same Navigator used by the CLI and the HTTP API;
all decision, retrieval and validation logic stays in src/privacy_nav.
"""
from __future__ import annotations

import sys
import threading
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from privacy_nav.config import get_settings  # noqa: E402
from privacy_nav.orchestrator import Navigator  # noqa: E402
from privacy_nav.retriever import IndexNotBuilt, build_index  # noqa: E402

st.set_page_config(page_title="P45 Privacy Policy Navigator", page_icon="🔒")


@st.cache_resource
def load_navigator() -> tuple[Navigator, threading.Lock]:
    s = get_settings()
    try:
        nav = Navigator(s)
    except IndexNotBuilt:
        build_index(s)
        nav = Navigator(s)
    return nav, threading.Lock()


nav, lock = load_navigator()

if "session_id" not in st.session_state:
    st.session_state.session_id = nav.new_session()
    st.session_state.messages = []
sid = st.session_state.session_id

with st.sidebar:
    st.header("Session")
    st.caption(f"session = `{sid}`")
    m = nav.retriever.manifest
    st.caption(f"embedder = {m['embedder']} · store = {m['store']} · generator = {nav.generator.name}")
    debug = st.toggle("Show retrieval details", value=False)
    if st.button("New conversation"):
        nav.store.delete(sid)
        del st.session_state.session_id
        st.rerun()
    with st.expander("Conversation state (memory)"):
        st.json(nav.state(sid).snapshot())

st.title("🔒 Data Privacy Policy Navigator")
st.caption("Ask about retention, consent, cookies, sharing or your rights. "
           "Answers quote Lumora's sample privacy notices with citations.")


def show_details(r: dict) -> None:
    with st.expander(f"intent={r['intent']} · followup={r['followup']} · "
                     f"scope={r['scope']} · {r['latency_ms']} ms"):
        st.markdown(f"**Resolved query:** {r['resolved_query'] or '—'}")
        for h in r["hits"]:
            st.text(f"{h['citation']:<12} score={h['score']:.3f} "
                    f"dense={h['dense']:.3f} lex={h['lexical']:.3f}")
        if r["validation"]:
            st.markdown("**Validation:** " + ", ".join(r["validation"]))
        if r["actions"]:
            st.markdown("**Actions:** " + ", ".join(r["actions"]))


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.text(msg["text"])
        if debug and msg.get("result"):
            show_details(msg["result"])

if prompt := st.chat_input("e.g. How long do you keep CCTV footage?"):
    st.session_state.messages.append({"role": "user", "text": prompt})
    with st.chat_message("user"):
        st.text(prompt)
    with lock:
        r = nav.handle(sid, prompt).to_dict()
    st.session_state.messages.append({"role": "assistant", "text": r["answer"], "result": r})
    with st.chat_message("assistant"):
        st.text(r["answer"])
        if debug:
            show_details(r)
