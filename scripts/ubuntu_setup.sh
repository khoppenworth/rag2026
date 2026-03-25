#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

sudo apt update && sudo apt -y upgrade
sudo apt -y install \
  build-essential \
  cmake \
  curl \
  git \
  pkg-config \
  python3-dev \
  python3-venv \
  rsync \
  ufw \
  unzip

DATA_DIR="${DATA_DIR:-/opt/msh-rag/data}"
MODEL_DIR="${MODEL_DIR:-/opt/msh-rag/models}"

sudo mkdir -p "${DATA_DIR}/qdrant" \
  "${DATA_DIR}/docs_incoming" \
  "${DATA_DIR}/docs_processed" \
  "${DATA_DIR}/cache" \
  "${DATA_DIR}/logs" \
  "${DATA_DIR}/open-webui" \
  "${MODEL_DIR}"
sudo chown -R "${USER}":"${USER}" "${DATA_DIR}" "${MODEL_DIR}"

python3 -m venv "${REPO_DIR}/.venv"
"${REPO_DIR}/.venv/bin/pip" install --upgrade pip
"${REPO_DIR}/.venv/bin/pip" install -r "${REPO_DIR}/api/requirements.txt"

echo
echo "Setup complete. Next steps:"
echo "1) cp .env.example .env && edit .env (set DATA_DIR and model path)"
echo "2) Download a GGUF instruct model into ${MODEL_DIR}/model.gguf"
echo "3) Run ./scripts/install_services.sh to install and start all services"
