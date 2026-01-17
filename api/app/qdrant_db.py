from qdrant_client import QdrantClient
from qdrant_client.http.models import (
    Distance,
    VectorParams,
    PayloadSchemaType,
    FieldCondition,
    MatchValue,
    Range,
    Filter,
)

from .config import settings

VECTOR_SIZE = 384  # bge-small-en-v1.5


def client() -> QdrantClient:
    return QdrantClient(url=settings.qdrant_url)


def ensure_collection() -> None:
    c = client()

    if not c.collection_exists(settings.collection_name):
        c.create_collection(
            collection_name=settings.collection_name,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )

    # Payload indexes for fast metadata filtering
    for field, schema in [
        ("department", PayloadSchemaType.KEYWORD),
        ("doc_type", PayloadSchemaType.KEYWORD),
        ("country", PayloadSchemaType.KEYWORD),
        ("confidentiality", PayloadSchemaType.KEYWORD),
        ("year", PayloadSchemaType.INTEGER),
        ("source_file", PayloadSchemaType.KEYWORD),
    ]:
        try:
            c.create_payload_index(
                collection_name=settings.collection_name,
                field_name=field,
                field_schema=schema,
            )
        except Exception:
            pass


def build_filter(filters: dict) -> Filter | None:
    must = []

    def eq(field: str, value: str):
        must.append(FieldCondition(key=field, match=MatchValue(value=value)))

    def year_range(ymin: int | None, ymax: int | None):
        if ymin is None and ymax is None:
            return
        must.append(FieldCondition(key="year", range=Range(gte=ymin, lte=ymax)))

    if not filters:
        return None

    for key in ["department", "doc_type", "country", "confidentiality", "source_file"]:
        v = filters.get(key)
        if v:
            eq(key, v)

    year_range(filters.get("year_min"), filters.get("year_max"))

    return Filter(must=must) if must else None
