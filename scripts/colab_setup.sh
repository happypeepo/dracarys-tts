#!/usr/bin/env bash
# One-command environment for a Colab runtime. Safe to run again after a restart.
# Installs exactly what uv.lock pins, including the CUDA build of PyTorch, so a Colab run and a
# local run use the same versions. It ignores Colab's preinstalled packages.
set -euo pipefail
cd "$(dirname "$0")/.."

command -v uv >/dev/null || python3 -m pip install --quiet uv
uv sync --locked --extra train --extra tts-data --no-dev
uv run --no-sync hv doctor
