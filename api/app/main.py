from __future__ import annotations

import os
import zipfile
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Header, HTTPException, UploadFile, File, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials

from pydantic import BaseModel

from .config import settings, parse_dept_models
from .qdrant_db import ensure_collection, client, build_filter
from .embeddings import embed_texts
from .citations import make_sources, format_sources_md
from .llm_client import llm_chat
from .ingest import ingest_pdfs

app = FastAPI(title="MSH RAG API", version="3.0")
security = HTTPBasic()

DEPT_MODELS = parse_dept_models(settings.dept_models)


def require_api_key(x_api_key: str | None):
    if settings.api_key and x_api_key != settings.api_key:
        raise HTTPException(status_code=401, detail="Invalid API key")


def require_admin(creds: HTTPBasicCredentials):
    # Simple constant-time-ish compare
    if creds.username != settings.admin_username or creds.password != settings.admin_password:
        raise HTTPException(status_code=401, detail="Unauthorized", headers={"WWW-Authenticate": "Basic"})


@app.on_event("startup")
def _startup():
    ensure_collection()


@app.get("/health")
def health():
    return {"status": "ok", "collection": settings.collection_name, "dept_models": DEPT_MODELS}


# ---------------------------
# RAG Search (internal)
# ---------------------------
class SearchRequest(BaseModel):
    query: str
    department: Optional[str] = None
    doc_type: Optional[str] = None
    country: Optional[str] = None
    confidentiality: Optional[str] = None
    year_min: Optional[int] = None
    year_max: Optional[int] = None
    source_file: Optional[str] = None
    top_k: Optional[int] = None


@app.post("/rag/search")
def rag_search(req: SearchRequest, x_api_key: str | None = Header(default=None)):
    require_api_key(x_api_key)

    q = client()
    top_k = int(req.top_k or settings.top_k)
    top_k = max(1, min(top_k, 50))

    query_vec = embed_texts([req.query])[0]
    qfilter = build_filter(req.model_dump(exclude_none=True))

    results = q.search(
        collection_name=settings.collection_name,
        query_vector=query_vec,
        limit=top_k,
        query_filter=qfilter,
        with_payload=True,
    )

    hits = []
    for r in results:
        score = float(r.score or 0.0)
        if score < settings.min_score:
            continue
        p = r.payload or {}
        hits.append({
            "score": score,
            "chunk_text": p.get("chunk_text", ""),
            "source_file": p.get("source_file", "unknown"),
            "department": p.get("department"),
            "page": p.get("page", 0),
        })

    return {"query": req.query, "hits": hits}


# ---------------------------
# OpenAI-Compatible API for Open WebUI
# ---------------------------
class OAChatReq(BaseModel):
    model: str
    messages: list[dict]
    temperature: Optional[float] = 0.2
    max_tokens: Optional[int] = 700
    stream: Optional[bool] = False


@app.get("/v1/models")
def v1_models(x_api_key: str | None = Header(default=None)):
    require_api_key(x_api_key)
    data = [{"id": mid, "object": "model"} for mid in DEPT_MODELS.keys()]
    return {"object": "list", "data": data}


@app.post("/v1/chat/completions")
def v1_chat_completions(req: OAChatReq, x_api_key: str | None = Header(default=None)):
    require_api_key(x_api_key)

    user_msg = None
    for m in reversed(req.messages):
        if m.get("role") == "user":
            user_msg = m.get("content", "")
            break
    if not user_msg:
        raise HTTPException(status_code=400, detail="No user message found")

    dept = DEPT_MODELS.get(req.model, "All")

    # Retrieve
    search_req = SearchRequest(
        query=user_msg,
        department=None if dept == "All" else dept,
        top_k=10,
    )
    search_result = rag_search(search_req, x_api_key=x_api_key)
    hits = search_result["hits"]

    sources = make_sources(hits)

    # Build LLM context with labeled sources
    context_blocks = []
    for s in sources[:10]:
        context_blocks.append(f"[{s.sid}] (page {s.page}) {s.snippet}")
    context = "\n\n".join(context_blocks)

    system_prompt = (
        "You are an internal assistant for Management Sciences for Health (MSH).\n"
        "Use ONLY the provided SOURCES to answer.\n"
        "Cite sources inline like [S1], [S2].\n"
        "If the sources do not contain the answer, say so clearly.\n"
        "Be concise and practical.\n"
    )

    llm_messages = [
        {"role": "system", "content": system_prompt},
        {"role": "system", "content": f"SOURCES:\n{context}"},
    ] + req.messages

    answer = llm_chat(
        llm_messages,
        temperature=float(req.temperature or 0.2),
        max_tokens=int(req.max_tokens or 700),
    )

    sources_md = format_sources_md(sources[:10])
    final = f"{answer}\n\n---\n### Sources\n{sources_md}"

    return {
        "id": "chatcmpl-mshrag",
        "object": "chat.completion",
        "created": 0,
        "model": req.model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": final},
            "finish_reason": "stop"
        }],
    }


# ---------------------------
# Admin Document Manager UI (browser upload + ingest)
# ---------------------------
ADMIN_UPLOAD_DIR = Path("/data/docs_incoming")
ADMIN_TMP_DIR = Path("/data/cache/admin_uploads")
ADMIN_TMP_DIR.mkdir(parents=True, exist_ok=True)


def _save_upload_file(upload: UploadFile, dest_path: Path):
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    with dest_path.open("wb") as f:
        while True:
            chunk = upload.file.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)


@app.get("/admin", response_class=HTMLResponse)
def admin_home(request: Request, creds: HTTPBasicCredentials = security):
    require_admin(creds)

    dept_options = "".join([f"<option value='{d}'>{d}</option>" for d in ["HR","Finance","SupplyChain","CountryPrograms","All"]])

    html = f"""
    <html>
    <head>
      <title>MSH RAG - Document Manager</title>
      <style>
        body {{ font-family: Arial, sans-serif; margin: 24px; }}
        .card {{ border: 1px solid #ddd; padding: 16px; border-radius: 10px; max-width: 860px; }}
        .row {{ margin: 12px 0; }}
        .small {{ color: #666; font-size: 13px; }}
        input, select {{ padding: 8px; width: 420px; }}
        button {{ padding: 10px 14px; cursor: pointer; }}
      </style>
    </head>
    <body>
      <h2>MSH RAG - Admin Document Manager</h2>
      <div class="card">
        <p class="small">
          Upload PDFs (or a ZIP of PDFs) to add them to the permanent RAG knowledge base.
          Files are stored under <code>/data/docs_incoming/&lt;Department&gt;</code> and then ingested into Qdrant.
        </p>

        <form action="/admin/upload" method="post" enctype="multipart/form-data">
          <div class="row">
            <label><b>Department</b></label><br/>
            <select name="department">{dept_options}</select>
          </div>

          <div class="row">
            <label><b>Confidentiality</b></label><br/>
            <select name="confidentiality">
              <option value="internal">internal</option>
              <option value="restricted">restricted</option>
              <option value="public">public</option>
            </select>
          </div>

          <div class="row">
            <label><b>Upload PDFs or ZIP</b></label><br/>
            <input type="file" name="files" multiple />
          </div>

          <div class="row">
            <button type="submit">Upload & Ingest</button>
          </div>
        </form>

        <hr/>
        <p><b>Ingestion Status</b></p>
        <p class="small">View last ingestion summary:</p>
        <a href="/admin/status">Open status</a>
      </div>
    </body>
    </html>
    """
    return HTMLResponse(html)


@app.get("/admin/status", response_class=HTMLResponse)
def admin_status(creds: HTTPBasicCredentials = security):
    require_admin(creds)

    status_file = Path("/data/logs/admin_last_ingest.json")
    if status_file.exists():
        content = status_file.read_text(encoding="utf-8")
    else:
        content = "{\"message\": \"No admin ingests have been run yet.\"}"

    html = f"""
    <html><head><title>MSH RAG - Status</title></head>
    <body style="font-family: Arial, sans-serif; margin: 24px;">
      <h3>Admin Ingestion Status</h3>
      <pre style="background:#f6f6f6; padding: 14px; border-radius: 10px;">{content}</pre>
      <p><a href="/admin">Back</a></p>
    </body></html>
    """
    return HTMLResponse(html)


@app.post("/admin/upload")
async def admin_upload(
    department: str = Form(...),
    confidentiality: str = Form("internal"),
    files: list[UploadFile] = File(...),
    creds: HTTPBasicCredentials = security,
):
    require_admin(creds)

    saved_paths: list[str] = []

    # Normalize department
    department = department.strip() or "All"
    if department == "All":
        # for "All", place in a shared folder
        dept_folder = "All"
    else:
        dept_folder = department

    target_dir = ADMIN_UPLOAD_DIR / dept_folder
    target_dir.mkdir(parents=True, exist_ok=True)

    # Save uploads
    for up in files:
        if not up.filename:
            continue
        name = up.filename.strip()
        tmp_path = ADMIN_TMP_DIR / name
        _save_upload_file(up, tmp_path)

        # If ZIP: extract PDFs
        if name.lower().endswith(".zip"):
            with zipfile.ZipFile(tmp_path, "r") as z:
                for member in z.namelist():
                    if member.lower().endswith(".pdf"):
                        out_path = target_dir / Path(member).name
                        with z.open(member) as src, out_path.open("wb") as dst:
                            dst.write(src.read())
                        saved_paths.append(str(out_path))
        elif name.lower().endswith(".pdf"):
            out_path = target_dir / Path(name).name
            tmp_path.replace(out_path)
            saved_paths.append(str(out_path))
        else:
            # ignore non-pdf files
            try:
                tmp_path.unlink(missing_ok=True)
            except Exception:
                pass

    # Ingest only uploaded files
    summary = ingest_pdfs(
        incoming_root=str(ADMIN_UPLOAD_DIR),
        processed_root=str(Path("/data/docs_processed")),
        incremental=True,
        move_processed=False,  # keep in incoming for audit, admins can move later
        only_paths=saved_paths,
    )

    # Store admin ingest summary
    status_file = Path("/data/logs/admin_last_ingest.json")
    status_file.parent.mkdir(parents=True, exist_ok=True)
    status_file.write_text(str(summary), encoding="utf-8")

    return RedirectResponse(url="/admin/status", status_code=303)
