#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

SERVICE_USER="${SERVICE_USER:-${USER}}"
SERVICE_GROUP="${SERVICE_GROUP:-$(id -gn "${SERVICE_USER}")}"
INSTALL_DIR="${INSTALL_DIR:-${REPO_DIR}}"
ENV_FILE="${ENV_FILE:-${INSTALL_DIR}/.env}"
SYSTEMD_DIR="${SYSTEMD_DIR:-/etc/systemd/system}"

if [[ ! -f "${ENV_FILE}" ]]; then
  echo "ERROR: Missing env file at ${ENV_FILE}."
  echo "Create it first: cp ${INSTALL_DIR}/.env.example ${ENV_FILE}"
  exit 1
fi

if ! command -v systemctl >/dev/null 2>&1; then
  echo "ERROR: systemctl not found. This script is for systemd-based Linux hosts."
  exit 1
fi

echo "Installing systemd units with:"
echo "  user/group: ${SERVICE_USER}:${SERVICE_GROUP}"
echo "  install dir: ${INSTALL_DIR}"
echo "  env file: ${ENV_FILE}"
echo

sudo install -d "${SYSTEMD_DIR}"

sudo tee "${SYSTEMD_DIR}/msh-qdrant.service" >/dev/null <<UNIT
[Unit]
Description=Qdrant Vector Database
After=network.target

[Service]
Type=simple
User=${SERVICE_USER}
Group=${SERVICE_GROUP}
WorkingDirectory=${INSTALL_DIR}
ExecStart=${INSTALL_DIR}/bin/qdrant --config-path ${INSTALL_DIR}/config/qdrant.yaml
Restart=on-failure

[Install]
WantedBy=multi-user.target
UNIT

sudo tee "${SYSTEMD_DIR}/msh-llama.service" >/dev/null <<UNIT
[Unit]
Description=MSH LLM Server (llama-cpp-python)
After=network.target

[Service]
Type=simple
User=${SERVICE_USER}
Group=${SERVICE_GROUP}
WorkingDirectory=${INSTALL_DIR}
EnvironmentFile=${ENV_FILE}
ExecStart=${INSTALL_DIR}/venvs/llm/bin/python -m llama_cpp.server --model \${LLM_MODEL_PATH} --host 0.0.0.0 --port 8001 --n-ctx \${LLM_N_CTX} --n-threads \${LLM_N_THREADS} --n-batch \${LLM_N_BATCH} --n-gpu-layers \${LLM_N_GPU_LAYERS} --n-parallel \${LLM_N_PARALLEL}
Restart=on-failure

[Install]
WantedBy=multi-user.target
UNIT

sudo tee "${SYSTEMD_DIR}/msh-rag-api.service" >/dev/null <<UNIT
[Unit]
Description=MSH RAG API
After=network.target msh-qdrant.service msh-llama.service
Requires=msh-qdrant.service msh-llama.service

[Service]
Type=simple
User=${SERVICE_USER}
Group=${SERVICE_GROUP}
WorkingDirectory=${INSTALL_DIR}
EnvironmentFile=${ENV_FILE}
ExecStart=${INSTALL_DIR}/.venv/bin/uvicorn api.app.main:app --host 0.0.0.0 --port 8010
Restart=on-failure

[Install]
WantedBy=multi-user.target
UNIT

sudo tee "${SYSTEMD_DIR}/msh-open-webui.service" >/dev/null <<UNIT
[Unit]
Description=Open WebUI (MSH)
After=network.target msh-rag-api.service
Requires=msh-rag-api.service

[Service]
Type=simple
User=${SERVICE_USER}
Group=${SERVICE_GROUP}
WorkingDirectory=${INSTALL_DIR}
EnvironmentFile=${ENV_FILE}
ExecStart=${INSTALL_DIR}/venvs/open-webui/bin/open-webui serve --host 0.0.0.0 --port 3000
Restart=on-failure

[Install]
WantedBy=multi-user.target
UNIT

sudo systemctl daemon-reload
sudo systemctl enable --now msh-qdrant.service
sudo systemctl enable --now msh-llama.service
sudo systemctl enable --now msh-rag-api.service
sudo systemctl enable --now msh-open-webui.service

echo "Done. Services are installed and started."
echo "Check status with: sudo systemctl status msh-rag-api.service"
