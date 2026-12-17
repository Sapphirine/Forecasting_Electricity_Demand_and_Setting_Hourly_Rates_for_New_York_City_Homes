#!/usr/bin/env bash
# Build the IEEE report with the same engine preference as the pooling paper.
set -euo pipefail
cd "$(dirname "$0")/.."
export SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH:-1797379200}"
mkdir -p deliverables
engine="${TECTONIC:-tectonic}"
if command -v "$engine" >/dev/null 2>&1; then
    flags=("$@")
    if [[ "${TEX_OFFLINE:-0}" == 1 && " ${flags[*]} " != *" --only-cached "* ]]; then
        flags+=(--only-cached)
    fi
    "$engine" --keep-logs "${flags[@]}" -o deliverables report/report.tex
elif command -v latexmk >/dev/null 2>&1; then
    cd report
    latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=../deliverables report.tex
else
    printf '%s\n' "Install Tectonic with its TeX bundle or latexmk with pdfLaTeX and IEEEtran." >&2
    exit 1
fi
