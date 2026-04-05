#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

MIN_UBUNTU_VERSION="20.04"
MIN_PYTHON_VERSION="3.8"
MIN_GIT_VERSION="2.25"
MIN_CMAKE_VERSION="3.16"
MIN_PIP_VERSION="20.0"

version_ge() {
  dpkg --compare-versions "$1" ge "$2"
}

require_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "ERROR: required command '$1' is not installed." >&2
    exit 1
  fi
}

require_version() {
  local name="$1"
  local current="$2"
  local minimum="$3"

  if version_ge "$current" "$minimum"; then
    echo "[OK] ${name} version ${current} (required >= ${minimum})"
  else
    echo "ERROR: ${name} version ${current} is below required ${minimum}" >&2
    exit 1
  fi
}

if [[ -r /etc/os-release ]]; then
  # shellcheck disable=SC1091
  source /etc/os-release
  if [[ "${ID:-}" != "ubuntu" ]]; then
    echo "ERROR: This installer supports Ubuntu only (detected: ${ID:-unknown})." >&2
    exit 1
  fi
  require_version "Ubuntu" "${VERSION_ID:-0}" "${MIN_UBUNTU_VERSION}"
else
  echo "ERROR: cannot detect operating system (/etc/os-release missing)." >&2
  exit 1
fi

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

require_cmd python3
require_cmd git
require_cmd cmake

python_version="$(python3 -c 'import sys; print(".".join(map(str, sys.version_info[:3])))')"
git_version="$(git --version | awk '{print $3}')"
cmake_version="$(cmake --version | awk 'NR==1{print $3}')"

require_version "Python" "${python_version}" "${MIN_PYTHON_VERSION}"
require_version "Git" "${git_version}" "${MIN_GIT_VERSION}"
require_version "CMake" "${cmake_version}" "${MIN_CMAKE_VERSION}"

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

pip_version="$("${REPO_DIR}/.venv/bin/pip" --version | awk '{print $2}')"
require_version "pip" "${pip_version}" "${MIN_PIP_VERSION}"

"${REPO_DIR}/.venv/bin/pip" install -r "${REPO_DIR}/api/requirements.txt"
"${REPO_DIR}/.venv/bin/pip" check

echo
echo "Setup complete. Next steps:"
echo "1) cp .env.example .env && edit .env (set DATA_DIR and model path)"
echo "2) Download a GGUF instruct model into ${MODEL_DIR}/model.gguf"
echo "3) Run ./scripts/install_services.sh to install and start all services"
