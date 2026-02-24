#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${1:-figures_out}"

mkdir -p "${OUT_DIR}"

# Resolve Python executable.
if command -v python >/dev/null 2>&1; then
  PYTHON_BIN="python"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="python3"
else
  echo "Error: neither python nor python3 is available in PATH." >&2
  exit 1
fi

# Use a writable Matplotlib cache directory for portability.
MPL_CFG="${OUT_DIR}/.mplconfig"
mkdir -p "${MPL_CFG}"

echo "Generating Section B figures into ${OUT_DIR} ..."
MPLBACKEND=Agg MPLCONFIGDIR="${MPL_CFG}" \
"${PYTHON_BIN}" generate_figures_8512.py --out_dir "${OUT_DIR}"

echo "Generating Section C figures into ${OUT_DIR} ..."
MPLBACKEND=Agg MPLCONFIGDIR="${MPL_CFG}" \
"${PYTHON_BIN}" generate_figures_8512_sectionC.py --out_dir "${OUT_DIR}"

echo "Done. Wrote PDFs to ${OUT_DIR}"
