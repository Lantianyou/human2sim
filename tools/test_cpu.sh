#!/usr/bin/env bash
# Synthetic user workflows only. No Docker, model downloads or sample datasets.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
python -m unittest discover -b -s tools/e2e/tests -v
cd robotic_grounding
export PYTHONPATH="source/robotic_grounding:flash_chord/src:virtuoso/src${PYTHONPATH:+:$PYTHONPATH}"
python -m pytest -q \
  ../tools/e2e/integration \
  groot_finetune/test_egomatrix_replay.py \
  groot_finetune/test_generated_artifact_chain.py::test_generated_artifact_chain
