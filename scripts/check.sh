#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

trap 'rm -f .coverage' EXIT

ruff check .
ruff format --check .
mypy image_processor.py benchmarks/benchmark.py
bandit -q image_processor.py benchmarks/benchmark.py
pytest --cov --cov-branch --cov-fail-under=100 --cov-report=term-missing
