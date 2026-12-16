#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "[1/2] Generating publication figures with WarpPlot..."
.venv/bin/python paper/generate_figures.py

echo "[2/2] Compiling Typst technical report -> paper/kestrel_technical_report.pdf..."
typst compile paper/kestrel_report.typ paper/kestrel_technical_report.pdf

ls -lh paper/kestrel_technical_report.pdf
echo "[done] Built paper/kestrel_technical_report.pdf"
