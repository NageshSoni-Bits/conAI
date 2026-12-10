# Microsoft Stream demo plan (target 16 minutes; allowed 12–20)

Every member speaks and runs their own code on screen. Put each member's real start and end times into CONTRIBUTIONS.md and report §8.

| Time | Who | What to show | Commands |
|---|---|---|---|
| 00:00–01:30 | Member 1 (coordinator) | Introduce the team and P45 (show the formula with your IDs), the problem, the two capabilities (L6, L7–L8) and the repository layout | `tree -L 2` or the GitHub page |
| 01:30–04:30 | Member 1 | Open `data/policies/customer_privacy_notice.md`. Explain why the corpus is chunked at clause level. Walk through `ingest.py` `parse_policy`. Build the index. Run the ingest tests and the retrieval evaluation, then explain Hit@1, Hit@3, MRR and the alpha sweep. **Challenge:** title dilution. | `python -m privacy_nav.cli --build-index`; `pytest tests/test_ingest_retrieval.py -k corpus -v`; `python scripts/evaluate_retrieval.py` |
| 04:30–08:00 | Member 2 | `embeddings.py`: LSA and the synonym map. `vector_store.py`: Chroma with explicit embeddings. `retriever.py`: the hybrid formula, scope filter, aspect re-rank, coverage. Show a `--debug` run with dense and lexical scores. **Challenge:** the "Pune" false match. | `pytest tests/test_ingest_retrieval.py -v`; CLI `--debug` with "How long do you keep CCTV footage?" |
| 08:00–11:30 | Member 3 | `generator.py`: sentence selection and the verbatim quote format; the LLM prompt and its fallback. `validators.py`: PII redaction, injection, output checks. Run the hallucination test. Show the refusal for "automated decision-making". **Challenge:** the single-word match. | `pytest tests/test_validation_generation.py -v`; CLI with the S6/S7 inputs |
| 11:30–15:30 | Member 4 | `orchestrator.py`: one turn end to end (read state → intent → `_resolve` → retrieve → ground → generate → write). `state.py`: the SQLite tables. Live multi-turn chat: CCTV → "What about for job applicants?" → `/state`. Restart the CLI with the same `--session` to show persistence. Briefly show the API with curl. **Challenge:** over-eager follow-up detection. | `python -m privacy_nav.cli --session demo --debug`; `python scripts/run_scenarios.py`; `pytest tests/test_conversation.py -v` |
| 15:30–16:30 | Member 1 | Results summary: 29/29 tests, 16/16 scenario turns, limitations, the planned Phase II extension | – |

Tips: use a font size of 16 or larger in the terminal. Each member says their name and BITS ID when they start. Run the commands live instead of showing screenshots.
