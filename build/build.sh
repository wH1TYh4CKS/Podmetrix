#!/usr/bin/env bash
# Build Podmetrix into a single self-contained binary with Nuitka.
# Nuitka compiles Python -> C -> native binary: this is both the "exe" and the
# code-obfuscation step. It is NOT uncrackable; see docs/superpowers/specs.
#
# Run on the TARGET OS (build Windows exe on Windows, Linux bin on Linux).
# Needs a display-capable machine for the final launch test (pywebview).
set -euo pipefail
cd "$(dirname "$0")/.."

python -m pip install -r requirements.txt -r build/requirements-build.txt

python -m nuitka \
  --standalone \
  --onefile \
  --assume-yes-for-downloads \
  --include-package=podmetrix \
  --include-data-dir=podmetrix/ui/web=podmetrix/ui/web \
  --output-filename=Podmetrix \
  --output-dir=build/dist \
  podmetrix/__main__.py

echo "Built: build/dist/Podmetrix"
