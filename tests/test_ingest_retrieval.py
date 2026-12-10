"""Unit tests for ingestion (Member 1) and retrieval (Member 2)."""
from pathlib import Path

import pytest

from privacy_nav.config import Settings
from privacy_nav.ingest import load_corpus, parse_policy
from privacy_nav.retriever import IndexNotBuilt, Retriever

ROOT = Path(__file__).resolve().parents[1]


def test_corpus_parses_into_unique_clauses():
    clauses = load_corpus(ROOT / "data" / "policies")
    assert {c.doc_id for c in clauses} == {"CPN", "CKP", "EPN", "DRS"}
    assert len(clauses) == len({c.clause_id for c in clauses}) >= 70
    cctv = next(c for c in clauses if c.clause_id == "CPN-6.5")
    assert cctv.citation == "[CPN §6.5]" and "30 days" in cctv.text and cctv.parent_title == "Retention"


def test_policy_without_front_matter_is_rejected(tmp_path):
    bad = tmp_path / "bad.md"
    bad.write_text("# No front matter\n### 1.1 X\ntext")
    with pytest.raises(ValueError):
        parse_policy(bad)


def test_retrieval_finds_cctv_retention_clause(retriever):
    ids = [h.clause.clause_id for h in retriever.search("How long do you keep CCTV footage?", aspect="retention")]
    assert {"CPN-6.5", "DRS-2.6"} & set(ids[:2])


def test_paraphrase_maps_to_biometric_clause(retriever):
    hits = retriever.search("Do you collect fingerprints or face scans?")
    assert hits[0].clause.clause_id == "CPN-2.6"


def test_scope_filter_restricts_documents(retriever):
    hits = retriever.search("how long are records kept", doc_scope=["EPN", "DRS"], k=6)
    assert hits and all(h.clause.doc_id in {"EPN", "DRS"} for h in hits)


def test_out_of_domain_query_has_low_coverage(retriever):
    assert retriever.coverage("What is the weather in Pune tomorrow?") < 0.4
    assert retriever.coverage("How long is CCTV footage kept?") == 1.0


def test_missing_index_raises_clear_error(tmp_path):
    with pytest.raises(IndexNotBuilt):
        Retriever(Settings(index_dir=tmp_path / "nothing"))
