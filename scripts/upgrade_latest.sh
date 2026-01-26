#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

BRANCH="${1:-main}"
VENV_DIR="${VENV_DIR:-${REPO_DIR}/.venv}"

cd "${REPO_DIR}"

echo "Fetching latest code from origin/${BRANCH}..."
git fetch origin "${BRANCH}"
git checkout "${BRANCH}"
git pull --ff-only origin "${BRANCH}"

if [ -d "${VENV_DIR}" ]; then
  echo "Updating Python environment..."
  "${VENV_DIR}/bin/pip" install -r "${REPO_DIR}/api/requirements.txt"
else
  echo "Skipping Python environment update (no venv at ${VENV_DIR})."
fi

echo "Restarting services (if installed)..."
sudo systemctl restart msh-qdrant.service || true
sudo systemctl restart msh-llama.service || true
sudo systemctl restart msh-rag-api.service || true
sudo systemctl restart msh-open-webui.service || true

echo "Upgrade complete."
