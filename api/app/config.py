import os
from pydantic import BaseModel

class Settings(BaseModel):
    data_dir: str = os.getenv("DATA_DIR", "/opt/msh-rag/data")
    qdrant_url: str = os.getenv("QDRANT_URL", "http://localhost:6333")
    collection_name: str = os.getenv("COLLECTION_NAME", "msh_docs")

    embed_model: str = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")

    chunk_tokens: int = int(os.getenv("CHUNK_TOKENS", "850"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "120"))

    top_k: int = int(os.getenv("TOP_K", "10"))
    min_score: float = float(os.getenv("MIN_SCORE", "0.15"))

    llm_base_url: str = os.getenv("LLM_BASE_URL", "http://localhost:8001")
    llm_model_id: str = os.getenv("LLM_MODEL_ID", "local-llama")

    api_key: str = os.getenv("API_KEY", "")

    dept_models: str = os.getenv("DEPT_MODELS", "msh-all=All")

    admin_username: str = os.getenv("ADMIN_USERNAME", "admin")
    admin_password: str = os.getenv("ADMIN_PASSWORD", "")

settings = Settings()


def parse_dept_models(raw: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for part in (raw or "").split(";"):
        part = part.strip()
        if not part or "=" not in part:
            continue
        k, v = part.split("=", 1)
        out[k.strip()] = v.strip()
    return out
