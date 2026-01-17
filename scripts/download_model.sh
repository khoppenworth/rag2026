#!/usr/bin/env bash
set -e

mkdir -p models

python3 -m pip install -U huggingface_hub

echo "Download a GGUF instruct model (7B Q4 recommended) and place it at:"
echo "  ./models/model.gguf"
echo
echo "Example (you may need to accept model terms first):"
echo "  huggingface-cli download bartowski/Qwen2.5-7B-Instruct-GGUF --include '*Q4_K_M*.gguf' --local-dir models"
echo "  mv models/*.gguf models/model.gguf"
