from __future__ import annotations

import json
import os
import time
import zipfile
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, Header, HTTPException, UploadFile, File, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials

from pydantic import BaseModel

from .config import settings, parse_dept_models
from .qdrant_db import ensure_collection, client, build_filter
from .embeddings import embed_texts
from .citations import make_sources, format_sources_md
from .llm_client import llm_chat
from .ingest import ingest_pdfs, list_ingested_files

app = FastAPI(title="MSH RAG API", version="3.0")
security = HTTPBasic()

DEPT_MODELS = parse_dept_models(settings.dept_models)
DATA_DIR = Path(settings.data_dir)
LOG_DIR = DATA_DIR / "logs"
ADMIN_UPLOAD_DIR = DATA_DIR / "docs_incoming"
ADMIN_TMP_DIR = DATA_DIR / "cache" / "admin_uploads"
PROCESSED_DIR = DATA_DIR / "docs_processed"
ADMIN_STATUS_FILE = LOG_DIR / "admin_last_ingest.json"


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


def _build_context_from_hits(hits: list[dict], max_sources: int = 10) -> tuple[str, list]:
    sources = make_sources(hits)
    context_blocks = []
    for s in sources[:max_sources]:
        context_blocks.append(f"[{s.sid}] (page {s.page}) {s.snippet}")
    context = "\n\n".join(context_blocks)
    return context, sources


def _rag_answer(
    query: str,
    hits: list[dict],
    temperature: float,
    max_tokens: int,
    system_prompt: str | None = None,
) -> tuple[str, list]:
    context, sources = _build_context_from_hits(hits)
    prompt = system_prompt or (
        "You are an internal assistant for Management Sciences for Health (MSH).\n"
        "Use ONLY the provided SOURCES to answer.\n"
        "Cite sources inline like [S1], [S2].\n"
        "If the sources do not contain the answer, say so clearly.\n"
        "Be concise and practical.\n"
    )
    llm_messages = [
        {"role": "system", "content": prompt},
        {"role": "system", "content": f"SOURCES:\n{context}"},
        {"role": "user", "content": query},
    ]
    answer = llm_chat(
        llm_messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return answer, sources


class RAGQueryRequest(BaseModel):
    query: str
    department: Optional[str] = None
    doc_type: Optional[str] = None
    country: Optional[str] = None
    confidentiality: Optional[str] = None
    year_min: Optional[int] = None
    year_max: Optional[int] = None
    source_file: Optional[str] = None
    top_k: Optional[int] = None
    temperature: Optional[float] = 0.2
    max_tokens: Optional[int] = 700
    include_sources: Optional[bool] = True
    include_hits: Optional[bool] = True
    include_context: Optional[bool] = False
    system_prompt: Optional[str] = None


@app.post("/rag/query")
def rag_query(req: RAGQueryRequest, x_api_key: str | None = Header(default=None)):
    require_api_key(x_api_key)

    search_req = SearchRequest(**req.model_dump(exclude={"temperature", "max_tokens", "include_sources", "include_hits", "include_context", "system_prompt"}))
    search_result = rag_search(search_req, x_api_key=x_api_key)
    hits = search_result["hits"]

    answer, sources = _rag_answer(
        query=req.query,
        hits=hits,
        temperature=float(req.temperature or 0.2),
        max_tokens=int(req.max_tokens or 700),
        system_prompt=req.system_prompt,
    )

    response = {
        "query": req.query,
        "answer": answer,
    }
    if req.include_sources:
        response["sources"] = sources
    if req.include_hits:
        response["hits"] = hits
    if req.include_context:
        response["context"] = _build_context_from_hits(hits)[0]
    return response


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

    context, sources = _build_context_from_hits(hits)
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


class DocumentsRequest(BaseModel):
    limit: Optional[int] = 250


@app.post("/rag/documents")
def rag_documents(req: DocumentsRequest, x_api_key: str | None = Header(default=None)):
    require_api_key(x_api_key)
    limit = None if req.limit is None else max(1, min(req.limit, 2000))
    docs = list_ingested_files(limit=limit)

    counts: dict[str, int] = {}
    for doc in docs:
        dept = doc.get("department") or "Unknown"
        counts[dept] = counts.get(dept, 0) + 1

    return {
        "total": len(docs),
        "by_department": counts,
        "documents": docs,
    }


class FeedbackRequest(BaseModel):
    query: str
    answer: str
    rating: str
    sources: Optional[list[dict]] = None
    metadata: Optional[dict] = None


@app.post("/rag/feedback")
def rag_feedback(req: FeedbackRequest, x_api_key: str | None = Header(default=None)):
    require_api_key(x_api_key)
    entry = {
        "query": req.query,
        "answer": req.answer,
        "rating": req.rating,
        "sources": req.sources or [],
        "metadata": req.metadata or {},
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    log_path = LOG_DIR / "rag_feedback.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")

    return {"status": "recorded"}


# ---------------------------
# Admin Document Manager UI (browser upload + ingest)
# ---------------------------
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
def admin_home(request: Request, creds: HTTPBasicCredentials = Depends(security)):
    require_admin(creds)

    dept_options = "".join([f"<option value='{d}'>{d}</option>" for d in ["HR","Finance","SupplyChain","CountryPrograms","All"]])

    html = f"""
    <html>
    <head>
      <title>MSH.org RAG - Document Manager</title>
      <style>
        :root {{
          color-scheme: light;
          --brand: #0b5fa5;
          --brand-dark: #083d6b;
          --text: #1f2937;
          --muted: #6b7280;
          --border: #e5e7eb;
          --surface: #ffffff;
          --page: #f6f8fb;
        }}
        * {{ box-sizing: border-box; }}
        body {{
          margin: 0;
          font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
          background: var(--page);
          color: var(--text);
        }}
        header {{
          background: linear-gradient(120deg, var(--brand-dark), var(--brand));
          color: #fff;
          padding: 28px 32px;
        }}
        header h1 {{
          margin: 0;
          font-size: 24px;
          letter-spacing: 0.2px;
        }}
        header p {{
          margin: 6px 0 0;
          color: rgba(255, 255, 255, 0.85);
          font-size: 14px;
        }}
        main {{
          padding: 28px 32px 48px;
        }}
        .card {{
          background: var(--surface);
          border: 1px solid var(--border);
          padding: 24px;
          border-radius: 14px;
          max-width: 920px;
          box-shadow: 0 12px 24px rgba(15, 23, 42, 0.08);
        }}
        .row {{ margin: 16px 0; }}
        .small {{ color: var(--muted); font-size: 13px; line-height: 1.5; }}
        label {{ font-weight: 600; }}
        input, select {{
          padding: 10px 12px;
          width: min(100%, 440px);
          border: 1px solid var(--border);
          border-radius: 8px;
          font-size: 14px;
        }}
        button {{
          padding: 10px 16px;
          border: none;
          border-radius: 999px;
          background: var(--brand);
          color: #fff;
          font-weight: 600;
          cursor: pointer;
          transition: background 0.2s ease;
        }}
        button:hover {{ background: var(--brand-dark); }}
        a {{ color: var(--brand); font-weight: 600; text-decoration: none; }}
        a:hover {{ text-decoration: underline; }}
        .divider {{
          border: none;
          border-top: 1px solid var(--border);
          margin: 24px 0;
        }}
        .badge {{
          display: inline-flex;
          align-items: center;
          gap: 8px;
          font-size: 12px;
          text-transform: uppercase;
          letter-spacing: 0.08em;
          color: var(--muted);
        }}
      </style>
    </head>
    <body>
      <header>
        <h1>MSH.org RAG Document Manager</h1>
        <p>Secure document ingestion for Management Sciences for Health knowledge services.</p>
      </header>
      <main>
        <div class="card">
          <span class="badge">Admin Portal</span>
          <p class="small">
            Upload PDFs (or a ZIP of PDFs) to add them to the permanent RAG knowledge base.
            Files are stored under <code>{ADMIN_UPLOAD_DIR}/&lt;Department&gt;</code> and then ingested into Qdrant.
          </p>

          <form action="/admin/upload" method="post" enctype="multipart/form-data">
            <div class="row">
              <label>Department</label><br/>
              <select name="department">{dept_options}</select>
            </div>

            <div class="row">
              <label>Confidentiality</label><br/>
              <select name="confidentiality">
                <option value="internal">internal</option>
                <option value="restricted">restricted</option>
                <option value="public">public</option>
              </select>
            </div>

            <div class="row">
              <label>Upload PDFs or ZIP</label><br/>
              <input type="file" name="files" multiple />
            </div>

            <div class="row">
              <button type="submit">Upload &amp; Ingest</button>
            </div>
          </form>

          <hr class="divider"/>
          <p><b>Ingestion Status</b></p>
          <p class="small">View the latest ingestion summary for audit and verification.</p>
          <a href="/admin/status">View status report</a>

          <hr class="divider"/>
          <p><b>Upgrade the stack</b></p>
          <p class="small">
            Follow the GitHub release upgrade checklist and restart the services safely.
          </p>
          <a href="/admin/upgrade">Open upgrade guide</a>
        </div>
      </main>
    </body>
    </html>
    """
    return HTMLResponse(html)


@app.get("/admin/upgrade", response_class=HTMLResponse)
def admin_upgrade(creds: HTTPBasicCredentials = Depends(security)):
    require_admin(creds)

    html = f"""
    <html>
    <head>
      <title>MSH.org RAG - Upgrade Guide</title>
      <style>
        body {
          margin: 0;
          font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
          background: #f6f8fb;
          color: #1f2937;
        }
        header {
          background: linear-gradient(120deg, #083d6b, #0b5fa5);
          color: #fff;
          padding: 20px 28px;
        }
        main { padding: 24px 28px 40px; }
        .card {
          background: #ffffff;
          border: 1px solid #e5e7eb;
          padding: 20px;
          border-radius: 12px;
          max-width: 900px;
        }
        code, pre {
          background: #f8fafc;
          border: 1px solid #e5e7eb;
          padding: 12px;
          border-radius: 8px;
          display: block;
          white-space: pre-wrap;
        }
        a { color: #0b5fa5; font-weight: 600; text-decoration: none; }
        a:hover { text-decoration: underline; }
        ol { padding-left: 18px; }
        li { margin-bottom: 10px; }
      </style>
    </head>
    <body>
      <header>
        <h2>MSH.org RAG Upgrade Guide</h2>
      </header>
      <main>
        <div class="card">
          <p>
            Use this checklist when applying a new GitHub release. Run commands on the
            host VM in the repo directory.
          </p>
          <ol>
            <li>Review the release notes and confirm the target tag.</li>
            <li>Back up <code>{DATA_DIR}/qdrant</code>, <code>{DATA_DIR}/docs_incoming</code>,
              <code>{DATA_DIR}/docs_processed</code>, and the Open WebUI data directory.</li>
            <li>Fetch the release and checkout the tag:
              <pre>git fetch --tags
git checkout &lt;release-tag&gt;</pre>
            </li>
            <li>Or auto-upgrade to the latest main branch:
              <pre>./scripts/upgrade_latest.sh</pre>
            </li>
            <li>Update <code>.env</code> if new settings are required by the release.</li>
            <li>Update the Python environments (if you use them):
              <pre>source .venv/bin/activate
pip install -r api/requirements.txt</pre>
            </li>
            <li>Restart services (systemd example):
              <pre>sudo systemctl restart msh-qdrant
sudo systemctl restart msh-llama
sudo systemctl restart msh-rag-api
sudo systemctl restart msh-open-webui</pre>
            </li>
            <li>Verify health checks and the admin portal.</li>
          </ol>
          <p><a href="/admin">Back to document manager</a></p>
        </div>
      </main>
    </body>
    </html>
    """
    return HTMLResponse(html)


@app.get("/admin/status", response_class=HTMLResponse)
def admin_status(creds: HTTPBasicCredentials = Depends(security)):
    require_admin(creds)

    if ADMIN_STATUS_FILE.exists():
        content = ADMIN_STATUS_FILE.read_text(encoding="utf-8")
    else:
        content = "{\"message\": \"No admin ingests have been run yet.\"}"

    html = f"""
    <html>
    <head>
      <title>MSH.org RAG - Status</title>
      <style>
        body {{
          margin: 0;
          font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
          background: #f6f8fb;
          color: #1f2937;
        }}
        header {{
          background: linear-gradient(120deg, #083d6b, #0b5fa5);
          color: #fff;
          padding: 20px 28px;
        }}
        main {{ padding: 24px 28px 40px; }}
        pre {{
          background: #ffffff;
          border: 1px solid #e5e7eb;
          padding: 16px;
          border-radius: 12px;
          white-space: pre-wrap;
        }}
        a {{ color: #0b5fa5; font-weight: 600; text-decoration: none; }}
        a:hover {{ text-decoration: underline; }}
      </style>
    </head>
    <body>
      <header>
        <h2>MSH.org RAG Ingestion Status</h2>
      </header>
      <main>
        <pre>{content}</pre>
        <p><a href="/admin">Back to document manager</a></p>
      </main>
    </body>
    </html>
    """
    return HTMLResponse(html)


@app.post("/admin/upload")
async def admin_upload(
    department: str = Form(...),
    confidentiality: str = Form("internal"),
    files: list[UploadFile] = File(...),
    creds: HTTPBasicCredentials = Depends(security),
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
        processed_root=str(PROCESSED_DIR),
        incremental=True,
        move_processed=False,  # keep in incoming for audit, admins can move later
        only_paths=saved_paths,
    )

    # Store admin ingest summary
    ADMIN_STATUS_FILE.parent.mkdir(parents=True, exist_ok=True)
    ADMIN_STATUS_FILE.write_text(str(summary), encoding="utf-8")

    return RedirectResponse(url="/admin/status", status_code=303)
