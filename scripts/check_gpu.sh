#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")/.."
python3 utilities/gpu_diagnostics.py
