from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
ARTIFACT_DIR = ROOT / "artifacts"
GRAPH_DIR = ARTIFACT_DIR / "graph"
INDEX_DIR = ARTIFACT_DIR / "index"
DEMO_DIR = DATA_DIR / "demo"

PQA_JSONL = PROCESSED_DIR / "pqa_labeled.jsonl"
SOURCES_JSON = ARTIFACT_DIR / "sources.json"
INGEST_MANIFEST = ARTIFACT_DIR / "ingest_manifest.json"
EVAL_RESULTS = ARTIFACT_DIR / "eval_results.json"
EVAL_REPORT = ARTIFACT_DIR / "eval_report.md"
LEXICON_JSON = ARTIFACT_DIR / "lexicon.json"
EVAL_CACHE = ARTIFACT_DIR / "eval_pipeline.json"

for _path in (RAW_DIR, PROCESSED_DIR, ARTIFACT_DIR, GRAPH_DIR, INDEX_DIR, DEMO_DIR):
    _path.mkdir(parents=True, exist_ok=True)

_default_ca = RAW_DIR / "windows-roots.pem"


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    store: str = os.getenv("VERIMED_STORE", "auto")
    hydra_uri: str = os.getenv("HYDRA_URI", "bolt://127.0.0.1:7687")
    hydra_user: str = os.getenv("HYDRA_USER", "neo4j")
    hydra_token_file: Path = Path(
        os.getenv("HYDRA_TOKEN_FILE", str(ROOT / ".hydradb" / "auth-token"))
    )
    kuzu_path: Path = Path(
        os.getenv("VERIMED_KUZU_PATH", str(GRAPH_DIR / "verimed.kuzu"))
    )
    allow_local_fallback: bool = _env_bool("VERIMED_ALLOW_LOCAL_FALLBACK", True)
    reader: str = os.getenv("VERIMED_READER", "auto")
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    groq_model: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    groq_base_url: str = os.getenv(
        "GROQ_BASE_URL", "https://api.groq.com/openai/v1"
    )
    openrouter_api_key: str = os.getenv("OPENROUTER_API_KEY", "")
    openrouter_model: str = os.getenv(
        "OPENROUTER_MODEL", "openai/gpt-4o-mini"
    )
    openrouter_base_url: str = os.getenv(
        "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"
    )
    planner: str = os.getenv("VERIMED_PLANNER", "auto")
    openrouter_price_input_per_m: float = float(
        os.getenv("OPENROUTER_PRICE_INPUT_PER_M", "0.15")
    )
    openrouter_price_output_per_m: float = float(
        os.getenv("OPENROUTER_PRICE_OUTPUT_PER_M", "0.60")
    )
    embedding_model: str = os.getenv(
        "VERIMED_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"
    )
    embedding_dim: int = int(os.getenv("VERIMED_EMBEDDING_DIM", "384"))
    vector_top_k: int = int(os.getenv("VERIMED_VECTOR_TOP_K", "4"))
    graph_depth: int = int(os.getenv("VERIMED_GRAPH_DEPTH", "2"))
    graph_max_nodes: int = int(os.getenv("VERIMED_GRAPH_MAX_NODES", "60"))
    graph_budget_tokens: int = int(os.getenv("VERIMED_GRAPH_BUDGET_TOKENS", "1200"))
    price_input_per_m: float = float(os.getenv("PRICE_INPUT_PER_M", "0.59"))
    price_output_per_m: float = float(os.getenv("PRICE_OUTPUT_PER_M", "0.79"))
    dev_size: int = int(os.getenv("VERIMED_DEV_SIZE", "100"))
    seed: int = int(os.getenv("VERIMED_SEED", "13"))
    request_timeout: float = float(os.getenv("VERIMED_REQUEST_TIMEOUT", "30"))
    safety_limit: int = int(os.getenv("VERIMED_SAFETY_LIMIT", "30"))
    ca_bundle: str = os.getenv(
        "VERIMED_CA_BUNDLE", str(_default_ca) if _default_ca.exists() else ""
    )


def settings() -> Settings:
    return Settings()


def hydra_token() -> str:
    cfg = settings()
    try:
        return cfg.hydra_token_file.read_text(encoding="utf-8").strip()
    except OSError:
        return os.getenv("HYDRA_TOKEN", "")

