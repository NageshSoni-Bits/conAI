"""Central configuration. Every value can be overridden with an environment
variable (see .env.example). Nothing secret is hard-coded."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader so the project needs no python-dotenv dependency."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv(ROOT / ".env")


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class Settings:
    policy_dir: Path = field(default_factory=lambda: Path(_env("PN_POLICY_DIR", str(ROOT / "data" / "policies"))))
    index_dir: Path = field(default_factory=lambda: Path(_env("PN_INDEX_DIR", str(ROOT / "index"))))
    state_db: Path = field(default_factory=lambda: Path(_env("PN_STATE_DB", str(ROOT / "runtime" / "sessions.db"))))
    log_dir: Path = field(default_factory=lambda: Path(_env("PN_LOG_DIR", str(ROOT / "runtime" / "logs"))))

    # Retrieval (L6)
    embedder: str = _env("PN_EMBEDDER", "lsa")          # "lsa" (offline) or "minilm"
    vector_store: str = _env("PN_VECTOR_STORE", "chroma")  # "chroma" or "numpy"
    lsa_dims: int = int(_env("PN_LSA_DIMS", "75"))
    top_k: int = int(_env("PN_TOP_K", "4"))
    hybrid_alpha: float = float(_env("PN_HYBRID_ALPHA", "0.3"))  # weight of dense score
    min_score: float = float(_env("PN_MIN_SCORE", "0.25"))        # grounding threshold
    min_support: float = float(_env("PN_MIN_SUPPORT", "0.25"))    # share of query words in best clause
    min_coverage: float = float(_env("PN_MIN_COVERAGE", "0.4"))   # share of query words known to the corpus

    # Generation (L7-L8)
    llm_provider: str = _env("PN_LLM_PROVIDER", "none")  # none | openai | ollama
    openai_model: str = _env("PN_OPENAI_MODEL", "gpt-4o-mini")
    ollama_model: str = _env("PN_OLLAMA_MODEL", "llama3.1")
    ollama_url: str = _env("PN_OLLAMA_URL", "http://localhost:11434")
    llm_timeout_s: float = float(_env("PN_LLM_TIMEOUT", "20"))
    max_answer_sentences: int = int(_env("PN_MAX_SENTENCES", "3"))

    # Input controls (L2)
    max_input_chars: int = int(_env("PN_MAX_INPUT_CHARS", "500"))
    history_window: int = int(_env("PN_HISTORY_WINDOW", "6"))


def get_settings() -> Settings:
    return Settings()
