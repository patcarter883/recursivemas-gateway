#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)/RecursiveMAS"

if [ -d "$REPO_DIR/.git" ]; then
    echo "[setup] RecursiveMAS repo already present at $REPO_DIR"
    cd "$REPO_DIR" && git pull --ff-only || true
else
    echo "[setup] Cloning RecursiveMAS into $REPO_DIR ..."
    git clone https://github.com/RecursiveMAS/RecursiveMAS.git "$REPO_DIR"
fi

echo "[setup] Done. Repository at: $REPO_DIR"
