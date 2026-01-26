#!/usr/bin/env bash
set -e

MODEL_DIR="${MODEL_DIR:-/opt/msh-rag/models}"
mkdir -p "${MODEL_DIR}"

python3 -m pip install -U huggingface_hub

echo "Download a GGUF instruct model (7B Q4 recommended) and place it at:"
echo "  ${MODEL_DIR}/model.gguf"
echo
echo "Example (you may need to accept model terms first):"
echo "  huggingface-cli download bartowski/Qwen2.5-7B-Instruct-GGUF --include '*Q4_K_M*.gguf' --local-dir ${MODEL_DIR}"
echo "  mv ${MODEL_DIR}/*.gguf ${MODEL_DIR}/model.gguf"
