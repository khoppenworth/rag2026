from sentence_transformers import SentenceTransformer
import numpy as np
from .config import settings

_model = None


def get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        # CPU-only embeddings
        _model = SentenceTransformer(settings.embed_model, device="cpu")
    return _model


def embed_texts(texts: list[str]) -> list[list[float]]:
    model = get_model()
    vecs = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=False,
        normalize_embeddings=True,
    )
    if isinstance(vecs, np.ndarray):
        return vecs.tolist()
    return vecs
