# MSH.org RAG Stack (Qdrant + Open WebUI + Entra SSO + Admin Document Manager)

This repo deploys a **secure internal RAG system** for **Management Sciences for Health (MSH.org)** that runs on a **single Ubuntu VM** (or localhost) and supports:

- **Qdrant** vector database with fast metadata filters (department, doc type, confidentiality, etc.)
- **CPU embeddings** using `BAAI/bge-small-en-v1.5` (fast + high quality)
- **Bulk + incremental ingestion** for **14,000 PDFs** (up to 35MB each)
- **LLM generation** with **real citations**: PDF file path + **page number**
- **Open WebUI** as the staff-facing UI
- **Azure Entra ID (Azure AD) OIDC login** for all staff
- **Manual admin login** via a dedicated **Document Manager portal** (browser upload + ingest)

---

## Architecture

**Open WebUI (SSO)** → uses OpenAI-compatible endpoint → **RAG API** (`rag_api`)

RAG API:
1. embeds query (CPU)
2. retrieves relevant chunks from Qdrant (with department filters)
3. calls local LLM (OpenAI-compatible llama-cpp-python server)
4. returns answer + citations

## Verba-inspired RAG API endpoints

The API now mirrors common Verba-style flows so you can build lightweight clients
without needing OpenAI chat formats:

- `POST /rag/query`: One-shot retrieve + answer (optionally return hits/context).
- `POST /rag/documents`: List ingested documents with departments and hashes.
- `POST /rag/feedback`: Store thumbs-up/down style feedback for answers.

Example query:

```json
{
  "query": "What is the HR travel policy?",
  "department": "HR",
  "top_k": 8,
  "include_context": true
}
```

Admin uploads new documents via:
- `http://<vm>:8010/admin` (Basic Auth)

---

# Quick Start

## 1) Provision the VM (or workstation)

Recommended minimum:
- **32 GB RAM**
- **4 GB VRAM** (optional; this stack runs fine CPU-only but LLM will be faster with GPU)
- **500 GB SSD** (recommended for PDFs + extracted text + indexes)
- Ubuntu 22.04 or 24.04
- Docker Engine 24+ (or Docker Desktop if running locally)

If you're deploying to localhost instead of a VM, ensure the following ports are free:
- **3000** (Open WebUI)
- **8010** (RAG API)
- **6333** (Qdrant)
- **8001** (llama.cpp server)

---

## Admin access options (recommended)

This deployment supports **two admin flows**:

1) **Entra ID (SSO) for all staff** (primary login)
2) **Manual local admin login** for break-glass / bootstrap

### Manual local admin (bootstrap)
Open WebUI can auto-create the first admin user on a fresh install if you set:
- `WEBUI_ADMIN_EMAIL`
- `WEBUI_ADMIN_PASSWORD`
- `WEBUI_ADMIN_NAME`

These are included in `.env.example`. This is the cleanest way to guarantee an admin account exists even when `ENABLE_SIGNUP=false`.

After startup, you can log in locally at Open WebUI with this email/password, and keep signups disabled for everyone else.


## 2) Install Docker and initialize folders

```bash
git clone <YOUR_GITHUB_REPO_URL>
cd msh-rag-qdrant-openwebui
./scripts/ubuntu_setup.sh
```

Log out and back in (or run `newgrp docker`) so you can run Docker without sudo.

---

## 3) Configure environment variables

```bash
cp .env.example .env
nano .env
```

You **must** set:
- `WEBUI_URL`
- `WEBUI_SECRET_KEY`
- `RAG_API_KEY`
- `ADMIN_USERNAME` / `ADMIN_PASSWORD`
- Entra ID settings (below)

> Note: `.env` is **not** committed to source control. Use the provided `.env.example` as a starting point.

### Localhost quick-start (no SSO)

If you're running locally without Azure Entra SSO, set these values in `.env`:

```bash
WEBUI_URL="http://localhost:3000"
OPENID_REDIRECT_URI="http://localhost:3000/oauth/oidc/callback"
ENABLE_OAUTH_SIGNUP="false"
ENABLE_SIGNUP="true"
```

Then leave the `OPENID_PROVIDER_URL`, `OAUTH_CLIENT_ID`, and `OAUTH_CLIENT_SECRET` values blank (or comment them out). You can still log in with the local admin bootstrap credentials.

---

# Azure Entra ID (Azure AD) SSO Setup

### 4) Create an App Registration

1. **Entra ID → App registrations → New registration**
2. Name: `MSH RAG OpenWebUI`
3. Supported account type: choose your org policy
4. Redirect URI:
   - Type: **Web**
   - Value: `https://YOUR_WEBUI_URL/oauth/oidc/callback`

### 5) Create a client secret

- App registration → Certificates & secrets → New client secret
- Copy it into `.env`

### 6) Fill `.env`

Use Microsoft well-known openid configuration:

`https://login.microsoftonline.com/{TENANT_ID}/v2.0/.well-known/openid-configuration`

Example `.env`:

```bash
OPENID_PROVIDER_URL="https://login.microsoftonline.com/<TENANT_ID>/v2.0/.well-known/openid-configuration"
OAUTH_CLIENT_ID="<CLIENT_ID>"
OAUTH_CLIENT_SECRET="<CLIENT_SECRET>"
OPENID_REDIRECT_URI="https://YOUR_WEBUI_URL/oauth/oidc/callback"
```

### 7) Restrict access to staff only (recommended)

Entra ID → **Enterprise applications** → your app → **Users and groups**
- Assign only MSH staff groups who should access the system

---

# Local LLM Model Setup

## 8) Download a GGUF model

Place an instruct model at:

`./models/model.gguf`

If your model lives in a different directory (for example `./.model/model.gguf`),
set `LLM_MODEL_FILE` in `.env` to that full host path so it is mounted at
`/models/model.gguf` inside the container.

Recommended for 32GB RAM:
- **7B instruct** in **Q4** quantization

Example:
- `Qwen2.5-7B-Instruct-GGUF (Q4_K_M)`

Download helper:

```bash
./scripts/download_model.sh
```

## Optional: NVIDIA 10GB GPU + 32GB RAM preconfiguration

This stack ships with an optional GPU override file that enables CUDA builds and
recommended llama.cpp server settings for a **10GB NVIDIA GPU** paired with
**32GB RAM** (ideal for 7B Q4 GGUFs).

1) Install NVIDIA Container Toolkit on the host.
2) Update `.env` with the suggested values (you can start with these):

```bash
LLM_N_CTX="8192"
LLM_N_THREADS="8"
LLM_N_BATCH="1024"
LLM_N_GPU_LAYERS="35"
LLM_N_PARALLEL="1"
LLAMA_FORCE_CMAKE="1"
LLAMA_CMAKE_ARGS="-DGGML_CUDA=on"
```

3) Launch with the GPU override:

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
```

Notes:
- `LLM_N_GPU_LAYERS=35` fully offloads most 7B Q4 models to a 10GB GPU. Reduce
  this if you run out of VRAM.
- `LLM_N_BATCH=1024` is tuned for 32GB RAM; lower if you see memory pressure.

---

# Start the system

## 9) Launch services

```bash
docker compose up -d --build
```

Open:
- Open WebUI (staff): `http://<vm>:3000` or `http://localhost:3000`
- Admin Document Manager: `http://<vm>:8010/admin` or `http://localhost:8010/admin`

---

# First-run steps (IMPORTANT)

## 10) Create the first Open WebUI admin account

Open WebUI stores its user DB in a volume.

Recommended approach:
1. Temporarily set `ENABLE_SIGNUP=true` (in compose) for the first boot
2. Create the first user (your admin)
3. Set them to Admin in Open WebUI
4. Turn signup off again

If you prefer: keep `ENABLE_SIGNUP=false` permanently and rely only on Entra SSO.

---

# Ingestion (Bulk + Incremental)

## Recommended ingestion workflow

### A) Bulk upload (fast)

Use `rsync` to upload large datasets:

```bash
rsync -avh --progress /local/pdfs/ user@vm:/opt/msh-rag/docs_incoming/
```

Use department folders:

```
docs_incoming/
  HR/
  Finance/
  SupplyChain/
  CountryPrograms/
  All/
```

### B) Bulk ingest (command)

Run ingestion (processes all PDFs under docs_incoming):

```bash
docker exec -it msh_rag_api python -c "from app.ingest import ingest_pdfs; print(ingest_pdfs())"
```

This is incremental by default (skips unchanged files).

---

## Admin UI ingestion (recommended for ongoing updates)

Admins can upload new documents directly in a browser:

- `http://<vm>:8010/admin`

Features:
- upload multiple PDFs OR a ZIP of PDFs
- choose department + confidentiality
- automatically ingests only the uploaded files
- shows last ingest status

Security:
- protected by Basic Auth using `.env`:
  - `ADMIN_USERNAME`
  - `ADMIN_PASSWORD`

---

# Department filtering for MSH

Open WebUI shows multiple “models” that map to department scopes:

- `msh-all` → no department filter
- `msh-hr` → department=HR
- `msh-finance` → department=Finance
- `msh-supplychain` → department=SupplyChain
- `msh-country` → department=CountryPrograms

To change these, edit `DEPT_MODELS` in `docker-compose.yml`.

---

# Health checks

RAG API:
```bash
curl http://localhost:8010/health
```

Qdrant:
```bash
curl http://localhost:6333/collections
```

---

# Operational best practices

## Nightly incremental ingest (optional)

1. Upload new PDFs into the correct department folder
2. Run:

```bash
docker exec -it msh_rag_api python -c "from app.ingest import ingest_pdfs; print(ingest_pdfs())"
```

## Backup

Backup these folders:
- `qdrant_data/` (vector index)
- `docs_incoming/` and/or `docs_processed/`
- `open-webui` volume (user database)

---

# Upgrade guide (GitHub releases)

Use this checklist whenever a new GitHub release is published.

1. **Read the release notes** and confirm whether new environment variables or migrations are required.
2. **Back up data** before updating:
   - `qdrant_data/`
   - `docs_incoming/` / `docs_processed/`
   - `open-webui` volume
3. **Fetch and checkout the release tag**:

```bash
git fetch --tags
git checkout <release-tag>
```

Alternatively, pull the latest main branch and rebuild using the helper script:

```bash
./scripts/upgrade_latest.sh
```

4. **Update `.env` if required** by the release notes.
5. **Pull and rebuild containers** (GPU users: include `-f docker-compose.gpu.yml`):

```bash
docker compose pull
docker compose up -d --build
```

6. **Verify the deployment**:
   - `http://<vm>:3000` (Open WebUI)
   - `http://<vm>:8010/admin` (Admin portal)
   - `curl http://localhost:8010/health`

The Admin Document Manager also includes a quick-reference upgrade checklist at
`http://<vm>:8010/admin/upgrade`.

---

# Future: Add SQL sources

Best approach:
- convert schema/table docs into text chunks (table name, column meanings, joins)
- ingest as text documents with metadata (department/system)

This avoids embedding raw row-level exports.

---

# Troubleshooting

## Open WebUI login issues
- Confirm `WEBUI_URL` matches the real public URL
- Confirm redirect URI matches exactly:
  - `<WEBUI_URL>/oauth/oidc/callback`

## LLM slow
- Choose a smaller GGUF model
- Reduce context (`N_CTX`) in docker-compose

## Some PDFs have no text
- They may be scanned images.
- Add OCR as a later enhancement only for those docs.
