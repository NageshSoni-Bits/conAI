"""Shared fixtures: build a fresh index and state DB in a temp folder so tests
never touch the developer's runtime data."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from privacy_nav.config import Settings  # noqa: E402
from privacy_nav.retriever import Retriever, build_index  # noqa: E402


@pytest.fixture(scope="session")
def settings(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("pn")
    s = Settings(policy_dir=ROOT / "data" / "policies", index_dir=tmp / "index",
                 state_db=tmp / "sessions.db", log_dir=tmp / "logs")
    build_index(s)
    return s


@pytest.fixture(scope="session")
def retriever(settings):
    return Retriever(settings)


@pytest.fixture()
def nav(settings, retriever):
    from privacy_nav.orchestrator import Navigator
    return Navigator(settings, retriever=retriever)
