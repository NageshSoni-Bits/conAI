"""Goal-directed dialogue orchestrator (L1-L3). Owner: Member 4.

One turn = perceive -> decide -> act -> validate -> update state:

  1. validate input (validators.check_input)            -> reject / redact
  2. classify intent with explicit rules                 -> greet/help/reset/list/legal/question
  3. resolve follow-ups using ConversationState          -> resolved query + doc scope
  4. retrieve (L6); if evidence is weak and a scope was applied, retry unscoped
  5. generate a grounded answer (L7-L8) and validate citations
  6. write state + trace (SQLite + JSONL)
"""
from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import asdict, dataclass, field

from .config import Settings, get_settings
from .generator import make_generator
from .retriever import Retriever, tokens
from .state import ConversationState, SessionStore
from .validators import DISCLAIMER, check_input

ASPECTS = {
    "retention": r"\b(keep|kept|retain\w*|how long|stor(e|ed|age)|delet\w*|period|overwrit\w*|archiv\w*)\b",
    "consent": r"\b(consent\w*|opt[- ]?(in|out)|withdraw\w*|unsubscrib\w*|permission|agree)\b",
    "sharing": r"\b(share\w*|shar(ing)|sell|sold|third[- ]part\w*|transfer\w*|abroad|disclos\w*|partner\w*)\b",
    "rights": r"\b(rights?|access|correct\w*|erase|erasure|request|grievance|complain\w*|nominat\w*)\b",
    "security": r"\b(breach\w*|secur\w*|hack\w*|encrypt\w*|leak\w*)\b",
    "collection": r"\b(collect\w*|gather\w*|what (personal )?data)\b",
    "purpose": r"\b(why|purpose|legal basis|use (my|your)|used for)\b",
}
ASPECT_HINT = {"retention": "kept for retention", "consent": "consent",
               "sharing": "shared with third parties", "rights": "rights request",
               "security": "security breach", "collection": "data collected", "purpose": "purpose legal basis"}

SCOPES = [  # (label, regex, doc ids)
    ("employees and applicants", r"\b(employee\w*|staff|payroll|salary|applicant\w*|candidate\w*|recruit\w*|"
                                r"hr|personnel|intern\w*|job|interview\w*|workplace)\b", ["EPN", "DRS"]),
    ("cookies", r"\b(cookie\w*|banner|tracking|tracker\w*|pixel\w*|do not track|privacy control)\b", ["CKP"]),
    ("customers", r"\b(customer\w*|shopper\w*|my account|order\w*|buyer\w*)\b", ["CPN", "DRS", "CKP"]),
]

FOLLOWUP_START = re.compile(r"^(and|also|what about|how about|what if|same for|then|but|is that|does that|"
                            r"and for|ok and)\b", re.I)
PRONOUN = re.compile(r"\b(it|that|this|they|them|those|these|its)\b", re.I)
PRIVACY_VOCAB = re.compile(r"\b(data|privacy|personal|consent|cookie|retention|record|notice|policy|dpo|"
                           r"footage|cctv|information|account|email|marketing|share|delete|rights?)\b", re.I)

INTENT_RULES = [
    ("reset", re.compile(r"^(reset|start over|new topic|clear( context)?|forget (that|it))\W*$", re.I)),
    ("greeting", re.compile(r"^(hi|hello|hey|good (morning|afternoon|evening)|namaste)\b[\w\s!.,]{0,20}$", re.I)),
    ("help", re.compile(r"^(help|\?|what can you do|how (do|does) (you|this) work)\W*", re.I)),
    ("list_docs", re.compile(r"\b(which|what|list)\b.*\b(documents|policies|notices|sources)\b.*\b(have|index\w*|"
                             r"cover|available|use)\b", re.I)),
    ("legal_advice", re.compile(r"\b(sue|lawsuit|my lawyer|legal action|should i (complain|file|go to court)|"
                                r"is (this|that|it) (legal|illegal)|compensation|my case)\b", re.I)),
]

MESSAGES = {
    "greeting": "Hello! I answer questions about Lumora's privacy notices: how long data is kept, consent and "
                "withdrawal, cookies, sharing, and your rights. Every answer cites the clause it comes from.",
    "help": "Ask things like: 'How long is CCTV footage kept?', 'How do I withdraw marketing consent?', "
            "'Do you use analytics cookies without consent?'. Follow-ups such as 'what about for employees?' "
            "keep the previous topic. Type 'reset' to start a new topic.",
    "reset": "Context cleared. What would you like to know?",
    "empty": "Please type a question about Lumora's privacy notices.",
    "too_long": "That message is longer than {n} characters. Please ask one focused question.",
    "no_letters": "I couldn't read a question there. Please ask in words, e.g. 'How long are invoices kept?'",
    "injection": "I can't change my instructions or reveal them. I can only answer questions about Lumora's "
                 "privacy notices, with citations.",
    "out_of_scope": "That's outside what I cover. I only answer questions about Lumora's privacy notices "
                    "(retention, consent, cookies, sharing, rights, security).",
    "no_evidence": "I couldn't find this in the indexed privacy notices, so I won't guess.{closest}",
    "clarify": "Which data do you mean? For example: customer accounts, orders/invoices, CCTV footage, "
               "call recordings, cookies, or employee/applicant records.",
    "legal_prefix": "I can't advise on your personal legal situation. What the notices say about raising "
                    "a concern:\n",
}


@dataclass
class TurnResult:
    session_id: str
    turn: int
    user_text: str
    intent: str
    answer: str
    resolved_query: str = ""
    followup: bool = False
    scope: str = "all notices"
    citations: list[str] = field(default_factory=list)
    hits: list[dict] = field(default_factory=list)
    generator: str = ""
    validation: list[str] = field(default_factory=list)
    actions: list[str] = field(default_factory=list)
    latency_ms: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def detect_aspect(text: str) -> str:
    for name, pat in ASPECTS.items():
        if re.search(pat, text, re.I):
            return name
    return ""


def subject_terms(text: str) -> list[str]:
    aspect_words = set()
    for pat in ASPECTS.values():
        aspect_words |= {m.group(0).lower() for m in re.finditer(pat, text, re.I)}
    generic = {"long", "kept", "keep", "retain", "retention", "period", "about", "what", "much", "time",
               "withdraw", "consent", "share", "shared", "sharing", "access", "request", "store", "stored",
               "erase", "erasure", "disclose", "partner", "partners", "tell", "please", "know", "want",
               "retained", "sale", "sell", "delete", "remove", "opt", "out"}
    return [t for t in tokens(text) if t not in generic and t not in aspect_words and len(t) > 2]


def detect_scope(text: str):
    for label, pat, ids in SCOPES:
        if re.search(pat, text, re.I):
            return label, ids
    return None, None


class Navigator:
    def __init__(self, settings: Settings | None = None, retriever: Retriever | None = None,
                 store: SessionStore | None = None, generator=None):
        self.s = settings or get_settings()
        self.retriever = retriever or Retriever(self.s)
        self.store = store or SessionStore(self.s.state_db)
        self.generator = generator or make_generator(self.s, self.retriever.embedder)
        self.s.log_dir.mkdir(parents=True, exist_ok=True)

    # ---------------- public API ----------------
    def new_session(self) -> str:
        return uuid.uuid4().hex[:10]

    def state(self, session_id: str) -> ConversationState:
        return self.store.load(session_id)

    def handle(self, session_id: str, message: str | None) -> TurnResult:
        t0 = time.perf_counter()
        st = self.store.load(session_id)                       # READ state
        st.turn_count += 1
        r = self._turn(st, message)
        r.latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        st.add("user", r.user_text, self.s.history_window)
        st.add("assistant", r.answer, self.s.history_window)
        self.store.save(st)                                    # WRITE state
        self.store.log_turn(st, r.user_text, r.intent, r.resolved_query, r.citations, r.answer, r.latency_ms)
        with open(self.s.log_dir / "trace.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"ts": time.time(), **r.to_dict(), "state": st.snapshot()}) + "\n")
        return r

    # ---------------- decision logic ----------------
    def _turn(self, st: ConversationState, message: str | None) -> TurnResult:
        chk = check_input(message, self.s.max_input_chars)
        base = dict(session_id=st.session_id, turn=st.turn_count, user_text=chk.text or "", scope=st.scope_label)
        actions = ["validate_input"] + [f"redact:{x}" for x in chk.redactions]
        if not chk.ok:
            msg = MESSAGES[chk.reason].format(n=self.s.max_input_chars)
            return TurnResult(**base, intent="invalid_input", answer=msg, validation=[chk.reason], actions=actions)
        if chk.injection:
            return TurnResult(**base, intent="injection_refused", answer=MESSAGES["injection"], actions=actions)

        text = chk.text
        intent = next((name for name, pat in INTENT_RULES if pat.search(text)), "question")
        actions.append(f"intent:{intent}")
        if intent == "reset":
            st.reset_topic()
            return TurnResult(**{**base, "scope": st.scope_label}, intent=intent, answer=MESSAGES["reset"],
                              actions=actions + ["state:reset"])
        if intent in ("greeting", "help"):
            return TurnResult(**base, intent=intent, answer=MESSAGES[intent], actions=actions)
        if intent == "list_docs":
            docs = {c.doc_id: c.doc_title for c in self.retriever.clauses}
            body = "\n".join(f"  • {t} ({d}, {sum(c.doc_id == d for c in self.retriever.clauses)} clauses)"
                             for d, t in sorted(docs.items()))
            return TurnResult(**base, intent=intent, answer="I search these Lumora documents:\n" + body,
                              actions=actions + ["read_index_manifest"])

        # ---- resolve the query against conversation state ----
        if intent == "legal_advice":
            query = "raise a grievance complaint Data Protection Board DPO respond"
            followup, scope_label, scope = False, "all notices", None
        else:
            query, followup, scope_label, scope = self._resolve(st, text)
            actions.append("resolve_followup" if followup else "standalone_query")
            if not followup and detect_aspect(text) and not subject_terms(text) and not st.last_query:
                return TurnResult(**base, intent="clarify", answer=MESSAGES["clarify"], resolved_query=query,
                                  actions=actions + ["ask_clarification"])

        # ---- retrieve (L6) with one corrective retry ----
        aspect = detect_aspect(query)
        hits = self.retriever.search(query, doc_scope=scope, aspect=aspect)
        actions.append(f"retrieve(scope={','.join(scope) if scope else 'all'})")
        if scope and (not hits or hits[0].score < self.s.min_score):
            hits = self.retriever.search(query, doc_scope=None, aspect=aspect)
            actions.append("retry_unscoped")
        top = hits[0].score if hits else 0.0
        res = dict(base, resolved_query=query, followup=followup, scope=scope_label,
                   hits=[h.to_dict() for h in hits], actions=actions)

        coverage = self.retriever.coverage(text) if not followup else 1.0
        support = self.retriever.support(query, hits)
        res["actions"] = actions + [f"grounding_check(top={top:.2f},coverage={coverage:.2f},support={support:.2f})"]
        if top < self.s.min_score or coverage < self.s.min_coverage or support < self.s.min_support:
            if not followup and (not PRIVACY_VOCAB.search(text) or coverage < self.s.min_coverage):
                return TurnResult(**res, intent="out_of_scope", answer=MESSAGES["out_of_scope"])
            closest = ""
            if hits:
                closest = " The closest sections I found are " + ", ".join(
                    f"{h.clause.citation} {h.clause.section_title}" for h in hits[:2]) + ", which don't answer it."
            return TurnResult(**res, intent="no_evidence", answer=MESSAGES["no_evidence"].format(closest=closest))

        # ---- generate + validate (L7-L8) ----
        good_hits = [h for h in hits if h.score >= self.s.min_score]
        gen = self.generator.generate(text if not followup else query, good_hits, st.history_text())
        res["actions"] = res["actions"] + [f"generate:{gen.mode}", "validate_output"]
        if gen.text == "NOT_IN_CONTEXT":
            return TurnResult(**res, intent="no_evidence", answer=MESSAGES["no_evidence"].format(closest=""),
                              generator=gen.mode)
        answer = (MESSAGES["legal_prefix"] + gen.text) if intent == "legal_advice" else gen.text

        # ---- update state (only for substantive answers) ----
        if intent == "question":
            st.last_query = query
            st.last_aspect = detect_aspect(query) or st.last_aspect
            if not followup:  # follow-ups inherit the subject; only a fresh question replaces it
                st.last_subject = subject_terms(text) or st.last_subject
            st.doc_scope, st.scope_label = scope, scope_label
        st.last_citations = gen.cited
        return TurnResult(**res, intent=intent, answer=answer, citations=gen.cited, generator=gen.mode,
                          validation=gen.validation)

    def _resolve(self, st: ConversationState, text: str):
        label, ids = detect_scope(text)
        aspect, subj = detect_aspect(text), subject_terms(text)
        has_ctx = bool(st.last_query)
        # A turn is a follow-up only if it signals one explicitly ("what about ...") or it
        # leans on the previous turn because it has no subject of its own ("how fast does that ...").
        followup = has_ctx and (bool(FOLLOWUP_START.match(text))
                                or (bool(PRONOUN.search(text)) and len(tokens(text)) <= 6)
                                or (not subj and len(tokens(text)) <= 3))
        if not followup:
            return text, False, label or "all notices", ids
        parts = [text]
        if not aspect and st.last_aspect:
            parts.append(ASPECT_HINT[st.last_aspect])            # carry the aspect ("how long ...")
        if (not subj or PRONOUN.search(text)) and st.last_subject:
            if not label:                                        # carry the subject unless audience changed
                parts.append(" ".join(st.last_subject))
        if label is None:                                        # keep previous document scope
            label, ids = st.scope_label, st.doc_scope
        return " ".join(parts), True, label, ids
