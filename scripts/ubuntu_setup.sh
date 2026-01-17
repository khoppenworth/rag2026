#!/usr/bin/env bash
set -e

sudo apt update && sudo apt -y upgrade
sudo apt -y install docker.io docker-compose-plugin git rsync ufw

sudo usermod -aG docker $USER || true

mkdir -p qdrant_data models docs_incoming docs_processed cache logs

echo
echo "Setup complete. Next steps:"
echo "1) cp .env.example .env && edit .env"
echo "2) Download a GGUF instruct model into ./models/model.gguf"
echo "3) docker compose up -d --build"
