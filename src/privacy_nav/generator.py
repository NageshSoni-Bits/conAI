"""Grounded answer generation (L7-L8 RAG). Owner: Member 3.

Two generators share one contract: given the question and the retrieved
clauses, return an answer whose every claim is tied to a [DOC §x.y] citation.

* ExtractiveGenerator (default, offline): picks the clause sentences most
  similar to the question and quotes them verbatim with their citation.
  Nothing is paraphrased, so it cannot invent policy content.
* LLMGenerator (optional, PN_LLM_PROVIDER=openai|ollama): asks a model to
  answer only from the supplied context. Its output must pass
  validators.check_output; otherwise the extractive answer is used instead.
"""
from __future__ import annotations

import json
import os
import re
import urllib.request
from dataclasses import dataclass

import numpy as np

from .retriever import Hit, tokens
from .validators import DISCLAIMER, check_output

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"(])")

SYSTEM_PROMPT = """You are the Lumora Privacy Policy Navigator.
Answer ONLY from the policy clauses in CONTEXT. Rules:
1. Every sentence that states a policy fact must end with the clause citation exactly as shown, e.g. [CPN §6.5].
2. Cite only clauses that appear in CONTEXT. Never invent periods, rights or contacts.
3. If CONTEXT does not answer the question, reply exactly: NOT_IN_CONTEXT
4. Give general information only; do not give legal advice about the user's personal situation.
5. At most 4 sentences. Plain text, no markdown headings."""

USER_TEMPLATE = """CONTEXT:
{context}

CONVERSATION SO FAR (for resolving references only, not a source of facts):
{history}

QUESTION: {question}"""


@dataclass
class Generated:
    text: str
    mode: str            # "extractive" | "llm" | "llm_fallback"
    cited: list[str]
    validation: list[str]


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in SENT_SPLIT.split(text) if len(s.strip()) > 3]


class ExtractiveGenerator:
    name = "extractive"

    def __init__(self, embedder, max_sentences: int = 3):
        self.embedder = embedder
        self.max_sentences = max_sentences

    def select(self, question: str, hits: list[Hit]) -> list[tuple[Hit, str, float]]:
        if not hits:
            return []
        top = hits[0].score
        # keep the top clause plus any clause scoring close to it
        usable = [h for h in hits if h.score >= 0.85 * top][:2]
        cands = [(h, s) for h in usable for s in _sentences(h.clause.text)]
        qv = self.embedder.encode([question])[0]
        sv = self.embedder.encode([s for _, s in cands])
        qt = set(tokens(question))
        scored = []
        for (h, s), v in zip(cands, sv):
            overlap = len(qt & set(tokens(s))) / max(1, len(qt))
            # sentence relevance + a prior for the clause's own retrieval score
            scored.append((h, s, 0.45 * float(np.dot(qv, v)) + 0.35 * overlap + 0.2 * h.score / top))
        scored.sort(key=lambda x: x[2], reverse=True)
        best = scored[0][2]
        # drop weakly related sentences so the answer stays focused; supporting clauses
        # (not the top-ranked one) must clear a higher bar to be included
        picked = [x for x in scored
                  if x[2] >= (0.6 if x[0] is usable[0] else 0.8) * best][: self.max_sentences]
        # always include the best sentence of the top clause so the main citation is present
        if not any(p[0] is usable[0] for p in picked):
            best_top = next(x for x in scored if x[0] is usable[0])
            picked = [best_top] + picked[: self.max_sentences - 1]
        # present in reading order: by clause rank, then position in clause
        order = {id(h): i for i, h in enumerate(usable)}
        picked.sort(key=lambda x: (order[id(x[0])], x[0].clause.text.find(x[1])))
        return picked

    def generate(self, question: str, hits: list[Hit], history: str = "") -> Generated:
        picked = self.select(question, hits)
        lines, last = [], None
        for h, s, _ in picked:
            c = h.clause
            if c.clause_id != last:
                lines.append(f"{c.doc_title} — {c.section_title} {c.citation}:")
                last = c.clause_id
            lines.append(f"  • “{s}”")
        text = "\n".join(lines) + "\n" + DISCLAIMER
        allowed = {h.clause.clause_id: h.clause.text for h in hits}
        chk = check_output(text, allowed)
        return Generated(text, "extractive", chk.cited, chk.problems)


class LLMGenerator:
    """Calls OpenAI or a local Ollama server with stdlib HTTP (no SDK needed)."""

    def __init__(self, provider: str, settings, fallback: ExtractiveGenerator, transport=None):
        self.provider, self.s, self.fallback = provider, settings, fallback
        self.name = f"llm:{provider}"
        self.transport = transport or self._http  # injectable for tests

    def _http(self, system: str, user: str) -> str:
        if self.provider == "openai":
            key = os.environ.get("OPENAI_API_KEY")
            if not key:
                raise RuntimeError("OPENAI_API_KEY not set")
            url = "https://api.openai.com/v1/chat/completions"
            body = {"model": self.s.openai_model, "temperature": 0,
                    "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
            headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        else:
            url = f"{self.s.ollama_url}/api/chat"
            body = {"model": self.s.ollama_model, "stream": False, "options": {"temperature": 0},
                    "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
            headers = {"Content-Type": "application/json"}
        req = urllib.request.Request(url, json.dumps(body).encode(), headers)
        with urllib.request.urlopen(req, timeout=self.s.llm_timeout_s) as r:
            data = json.loads(r.read())
        return data["choices"][0]["message"]["content"] if self.provider == "openai" else data["message"]["content"]

    def generate(self, question: str, hits: list[Hit], history: str = "") -> Generated:
        context = "\n".join(f"{h.clause.citation} {h.clause.section_title}: {h.clause.text}" for h in hits)
        try:
            raw = self.transport(SYSTEM_PROMPT, USER_TEMPLATE.format(context=context, history=history or "(none)",
                                                                     question=question)).strip()
        except Exception as exc:  # network down, bad key, timeout ...
            g = self.fallback.generate(question, hits)
            return Generated(g.text, "llm_fallback", g.cited, [f"llm_error:{type(exc).__name__}"])
        if raw.startswith("NOT_IN_CONTEXT"):
            return Generated("NOT_IN_CONTEXT", "llm", [], [])
        text = raw + "\n" + DISCLAIMER
        chk = check_output(text, {h.clause.clause_id: h.clause.text for h in hits})
        if not chk.ok:
            g = self.fallback.generate(question, hits)
            return Generated(g.text, "llm_fallback", g.cited, ["llm_rejected:" + "|".join(chk.problems)])
        return Generated(text, "llm", chk.cited, [])


def make_generator(settings, embedder):
    ext = ExtractiveGenerator(embedder, settings.max_answer_sentences)
    if settings.llm_provider in ("openai", "ollama"):
        return LLMGenerator(settings.llm_provider, settings, ext)
    return ext
