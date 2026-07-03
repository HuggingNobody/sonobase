#!/usr/bin/env bash
# Run the full local check suite: lint, format, type-check, tests.
set -euo pipefail

echo "==> ruff check"
ruff check .

echo "==> ruff format --check"
ruff format --check .

echo "==> mypy"
mypy

echo "==> pytest"
pytest -q

echo "All checks passed."
