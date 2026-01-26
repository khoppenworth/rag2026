import os
import json
import time
import uuid
import hashlib
import logging
from pathlib import Path
from typing import Any

from qdrant_client.http.models import PointStruct

from .config import settings
from .qdrant_db import client, ensure_collection
from .embeddings import embed_texts
from .chunking import chunk_words
from .pdf_extract import extract_pages

DATA_DIR = Path(settings.data_dir)
STATE_PATH = DATA_DIR / "cache" / "ingest_state.json"
DEFAULT_INCOMING = DATA_DIR / "docs_incoming"
DEFAULT_PROCESSED = DATA_DIR / "docs_processed"
logger = logging.getLogger(__name__)


def _load_state() -> dict[str, Any]:
    if not STATE_PATH.exists():
        return {"files": {}}
    try:
        with STATE_PATH.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {"files": {}}


def _save_state(state: dict[str, Any]):
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(STATE_PATH) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    os.replace(tmp, STATE_PATH)


def _sha256(path: str, block: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(block)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _dept_from_folder(incoming_root: str, file_path: str) -> str:
    rel = os.path.relpath(file_path, incoming_root)
    parts = rel.split(os.sep)
    return parts[0] if len(parts) >= 2 else "Unknown"


def _stable_id(file_sha: str, page: int, chunk_idx: int) -> str:
    base = f"{file_sha}:p{page}:c{chunk_idx}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, base))


def ingest_pdfs(
    incoming_root: str | None = None,
    processed_root: str | None = None,
    incremental: bool = True,
    move_processed: bool = True,
    only_paths: list[str] | None = None,
) -> dict[str, Any]:
    """Ingest PDFs to Qdrant with page-aware citations.

    - incremental=True skips unchanged files (mtime/size then sha256)
    - only_paths lets the admin UI ingest just uploaded files
    """
    incoming_root = incoming_root or str(DEFAULT_INCOMING)
    processed_root = processed_root or str(DEFAULT_PROCESSED)
    ensure_collection()
    q = client()

    state = _load_state()
    files_state = state.setdefault("files", {})

    if only_paths:
        pdfs = [p for p in only_paths if p.lower().endswith(".pdf")]
    else:
        pdfs = [str(p) for p in Path(incoming_root).rglob("*.pdf")]

    processed = 0
    skipped = 0
    chunks_total = 0
    errors = 0

    for pdf_path in pdfs:
        try:
            if not os.path.exists(pdf_path):
                continue

            st = os.stat(pdf_path)
            mtime = int(st.st_mtime)
            size = int(st.st_size)

            prev = files_state.get(pdf_path)
            if incremental and prev and prev.get("mtime") == mtime and prev.get("size") == size:
                skipped += 1
                continue

            sha = _sha256(pdf_path)
            if incremental and prev and prev.get("sha256") == sha:
                files_state[pdf_path] = {"sha256": sha, "mtime": mtime, "size": size}
                skipped += 1
                continue

            department = _dept_from_folder(incoming_root, pdf_path)
            file_name = os.path.basename(pdf_path)

            page_texts = extract_pages(pdf_path)

            points: list[PointStruct] = []

            for page, text in page_texts:
                if not (text or "").strip():
                    continue

                chunks = chunk_words(text, settings.chunk_tokens, settings.chunk_overlap)
                if not chunks:
                    continue

                vectors = embed_texts([c.text for c in chunks])

                for cobj, vec in zip(chunks, vectors):
                    pid = _stable_id(sha, page, cobj.chunk_idx)
                    payload = {
                        "chunk_text": cobj.text,
                        "source_file": pdf_path,
                        "file_name": file_name,
                        "department": department,
                        "doc_type": "PDF",
                        "country": None,
                        "confidentiality": "internal",
                        "year": None,
                        "sha256": sha,
                        "page": page,
                        "chunk_idx": int(cobj.chunk_idx),
                        "mtime": mtime,
                        "size": size,
                    }
                    points.append(PointStruct(id=pid, vector=vec, payload=payload))

            if not points:
                files_state[pdf_path] = {"sha256": sha, "mtime": mtime, "size": size}
                skipped += 1
                continue

            q.upsert(collection_name=settings.collection_name, points=points)

            files_state[pdf_path] = {"sha256": sha, "mtime": mtime, "size": size}
            processed += 1
            chunks_total += len(points)

            if move_processed and not only_paths:
                rel = os.path.relpath(pdf_path, incoming_root)
                dest = os.path.join(processed_root, rel)
                Path(os.path.dirname(dest)).mkdir(parents=True, exist_ok=True)
                os.replace(pdf_path, dest)

        except Exception:
            logger.exception("Failed to ingest PDF: %s", pdf_path)
            errors += 1

    _save_state(state)

    return {
        "pdf_found": len(pdfs),
        "processed": processed,
        "skipped": skipped,
        "chunks_added": chunks_total,
        "errors": errors,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def list_ingested_files(
    incoming_root: str | None = None,
    processed_root: str | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    incoming_root = incoming_root or str(DEFAULT_INCOMING)
    processed_root = processed_root or str(DEFAULT_PROCESSED)
    state = _load_state()
    files_state: dict[str, dict[str, Any]] = state.get("files", {})

    results: list[dict[str, Any]] = []
    for path, meta in files_state.items():
        if not path.lower().endswith(".pdf"):
            continue
        department = _dept_from_folder(incoming_root, path)
        location = "incoming" if path.startswith(incoming_root) else "processed"
        if path.startswith(processed_root):
            location = "processed"
        results.append({
            "path": path,
            "file_name": os.path.basename(path),
            "department": department,
            "sha256": meta.get("sha256"),
            "mtime": meta.get("mtime"),
            "size": meta.get("size"),
            "location": location,
        })

    results.sort(key=lambda r: (r.get("file_name") or "", r.get("path") or ""))
    if limit is not None:
        results = results[: max(0, limit)]
    return results
