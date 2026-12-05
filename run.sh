#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [[ ! -f "data/bakery.db" ]]; then
    echo "Error: data/bakery.db not found in $SCRIPT_DIR" >&2
    exit 1
fi

python src/pipeline.py
