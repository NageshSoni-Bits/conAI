# P45 — Data Privacy Policy Navigator

Conversational AI, Assignment 1 Phase I (S1-26_AIMLCZG521). Group `[ID]`.

A conversational assistant that answers retention, consent, cookie, sharing and rights questions about a sample organisation's privacy notices. Every answer quotes the clause it relies on and cites it as `[DOC §x.y]`. Questions the notices don't answer get a refusal, never a guess. Follow-up questions such as *"what about for job applicants?"* reuse the topic of the previous turn.

**Selected capabilities:** L6 semantic retrieval and L7–L8 grounded RAG, on top of an L1–L3 stateful conversation workflow.

The corpus (`data/policies/`) is **synthetic**. "Lumora Retail Pvt. Ltd." is a fictional organisation. The project uses no real personal data and no credentials.

## Architecture

```
User (CLI / FastAPI) → Orchestrator: validate input → rule-based intent → follow-up resolution (reads state)
   → hybrid retrieval over Chroma + BM25 (L6) → grounding check → extractive or LLM answer with citations (L7–L8)
   → output validation (citations ⊆ retrieved, verbatim quotes, disclaimer) → write state (SQLite) + trace log
```
Diagrams: `docs/diagrams/architecture.png`, `docs/diagrams/turn_flow.png`.

| Path | Purpose | Owner |
|---|---|---|
| `src/privacy_nav/ingest.py` | Parse policy markdown into clause chunks | Member 1 |
| `scripts/evaluate_retrieval.py`, `data/eval/` | Retrieval evaluation (Hit@k, MRR, rejection) | Member 1 |
| `src/privacy_nav/embeddings.py`, `vector_store.py`, `retriever.py` | LSA embedder, Chroma store, hybrid retrieval | Member 2 |
| `src/privacy_nav/generator.py`, `validators.py` | Grounded generation, input/output controls | Member 3 |
| `src/privacy_nav/orchestrator.py`, `state.py`, `cli.py`, `api.py` | Dialogue logic, state, interfaces | Member 4 |
| `scripts/run_scenarios.py` | Executes use cases, saves transcripts | Member 4 |

## Prerequisites
- Python 3.11 or later. The project was tested on 3.13.
- No API key or GPU is needed. The default embedder (TF-IDF + SVD) and the extractive generator run offline.

## Setup and run
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                    # optional
export PYTHONPATH=src                                   # Windows PowerShell: $env:PYTHONPATH="src"

python -m privacy_nav.cli --build-index                 # 1. build the index (~1 s)
python -m privacy_nav.cli --debug                       # 2. chat (shows intent, resolved query, hits)
python -m privacy_nav.cli --script evidence/cli_demo_inputs.txt --debug   # scripted demo
uvicorn privacy_nav.api:app --app-dir src --port 8000   # optional HTTP API
```
In the CLI, `/state` prints the stored conversation state, `/sources` prints the last citations and `/quit` exits.

### Expected input and output
```
You> How long do you keep CCTV footage?
Navigator> Data Retention Schedule — CCTV [DRS §2.6]:
  • “Store CCTV footage: 30 days, then automatically overwritten.”
Customer Privacy Notice — CCTV footage [CPN §6.5]:
  • “CCTV footage is kept for 30 days and then overwritten automatically, unless ...”
Note: general information from Lumora's sample privacy notices, not legal advice.
You> What about for job applicants?
Navigator> Employee and Applicant Privacy Notice — Unsuccessful applicants [EPN §4.1]:
  • “Data about unsuccessful applicants is kept for 6 months after the recruitment decision.” ...
```

### Optional LLM mode
Set `PN_LLM_PROVIDER=openai` with an `OPENAI_API_KEY`, or set `PN_LLM_PROVIDER=ollama` with a local Ollama server. The model answers only from the retrieved clauses. If its answer cites a clause that was not retrieved, contains a quote that is not in the source, or the call fails, the extractive answer is used instead. Unit tests cover this behaviour with a stubbed model. Live LLM calls were not part of the recorded evidence.

## Tests and evidence
```bash
python -m pytest -v                       # 29 tests: unit, functional (F1–F7), negative (N1–N6)
python scripts/run_scenarios.py           # 8 scenarios / 16 turns → evidence/transcripts/*.md
python scripts/evaluate_retrieval.py      # → evidence/retrieval_eval.md
```
Current results are 29 of 29 tests passing and 16 of 16 scenario turns passing. On the 30 in-domain gold questions, hybrid retrieval scores Hit@1 0.700, Hit@3 0.967 and MRR 0.828. All 6 out-of-domain questions are rejected, and 2 of 30 in-domain questions are falsely rejected.

## Limitations
- On this 76-clause corpus, LSA is a weak semantic model. BM25 alone ranks better at rank 1 (Hit@1 0.833). The hybrid keeps the same Hit@3 and adds paraphrase tolerance (see report §7).
- The follow-up resolver and intent detection are rule-based. Unusual phrasings can be misread.
- Extractive answers sometimes include a loosely related supporting clause.
- Grounding thresholds were tuned on a small gold set.
- The MiniLM embedder and live LLM paths are optional and were not exercised in the submitted evidence.

## Team ownership
See `CONTRIBUTIONS.md`. Repository tag for this phase: `assignment-1`.
