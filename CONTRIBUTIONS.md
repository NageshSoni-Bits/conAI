# Contribution matrix — Group [ID], P45 Data Privacy Policy Navigator

Project number: P = ((5239 + 5078 + 5715 + 5312) mod 50) + 1 = (21,344 mod 50) + 1 = 44 + 1 = **P45**.

Each member commits **their own files from their own GitHub account**, so the commit IDs below come from the real history. Fill in the commit IDs and video timestamps after recording.

| Member | BITS ID | Technical responsibility | Source files / functions | Tests owned | Experimental / review artifact | Cross-module review | Commit IDs | Video |
|---|---|---|---|---|---|---|---|---|
| 1 — Varun Kubba (coordinator) | 2025AA05239 | Corpus design, clause ingestion, retrieval evaluation | `data/policies/*.md`; `ingest.py`: `parse_policy`, `load_corpus`, `Clause`; `scripts/evaluate_retrieval.py`; `data/eval/gold_questions.jsonl` | `test_corpus_parses_into_unique_clauses`, `test_policy_without_front_matter_is_rejected` | `evidence/retrieval_eval.md` (alpha and threshold sweep, ablation) | Reviews Member 2's retriever against the gold set | [0911c11901bf9cbfce0b72d0ff88069ff80ef22c, 4bdc045adc4397597f9e7931e7dc6627849a9f07] | [00:00-3:15] |
| 2 — Uttam Kumar | 2025AA05078 | Semantic retrieval (L6): embedder, Chroma store, hybrid scoring | `embeddings.py`: `LSAEmbedder`, `SYNONYMS`; `vector_store.py`: `ChromaStore`, `NumpyStore`; `retriever.py`: `build_index`, `Retriever.search`, `coverage`, `support`, `BM25` | `test_retrieval_finds_cctv_retention_clause`, `test_paraphrase_maps_to_biometric_clause`, `test_scope_filter_restricts_documents`, `test_out_of_domain_query_has_low_coverage`, `test_missing_index_raises_clear_error` | Dense-only vs lexical-only vs hybrid comparison | Reviews Member 3's use of retrieval scores in generation | [6a6897f97623126a58559f2df090b7255f887d98] | [03:15- 8:10] |
| 3 — Nagesh Soni | 2025AA05715 | Grounded RAG (L7–L8) and input/output controls | `generator.py`: `ExtractiveGenerator.select/generate`, `LLMGenerator`, `SYSTEM_PROMPT`; `validators.py`: `check_input`, `check_output` | All tests in `tests/test_validation_generation.py` | Hallucination test: stubbed LLM with an invented citation → fallback | Reviews Member 4's handling of refusal paths | [6c96615adc7789688d698032aef4eed4f33b36f6] | [8:10 -12:12] |
| 4 — Vaahika Thakur | 2025AB05312 | Dialogue workflow (L1–L3), conversation state, CLI/API, scenario runner | `orchestrator.py`: `Navigator.handle/_turn/_resolve`, `detect_aspect`, `detect_scope`; `state.py`: `ConversationState`, `SessionStore`; `cli.py`; `api.py`; `scripts/run_scenarios.py` | `tests/test_conversation.py` (F1–F7, N1–N6) | `evidence/transcripts/S1–S8.md`, latency figures | Reviews Member 1's ingestion for clause-ID stability | [ab9d05723ead7ac4a5764dde40420c06c5e0f20e, a2bfbd99a25e4bbf1266f4ceb99b38c29413d9d9] | [12:12–16:09] |

## Technical challenge resolved (one per member — confirm or replace with your own)
- **Member 1.** At first the clause text was embedded with the document title. Every clause in a document then looked alike. Removing the title and keeping the section headings fixed this. It was verified on the gold set.
- **Member 2.** The query "weather in Pune tomorrow" scored 0.97 dense similarity because "Pune" appears in the DPO address. A vocabulary-coverage factor fixed this: score × √coverage, with rejection below 0.4 coverage.
- **Member 3.** "Automated decision-making" matched a recruitment clause on the single word "decision". A clause-support check fixed this: at least 25% of the query's words must appear in the best clause.
- **Member 4.** "How do I withdraw consent…" was wrongly treated as a follow-up of the previous cookie question and inherited its scope. Follow-up detection was narrowed to explicit cues, short pronoun questions, or questions without a subject.

## Individual AI-use declarations
Each member adds a short declaration covering the tool, what it helped with, and what they changed, tested and can explain (see report §10).
