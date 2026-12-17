#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH:-1797379200}"
if command -v tectonic >/dev/null 2>&1; then
    engine=tectonic
elif test -x ../../.local-tools/bin/tectonic; then
    engine=../../.local-tools/bin/tectonic
else
    latexmk -pdf -interaction=nonstopmode -halt-on-error weather-value-main.tex
    exit
fi
flags=()
if [[ "${TEX_OFFLINE:-0}" == 1 ]]; then flags+=(--only-cached); fi
"$engine" -k --keep-logs "${flags[@]}" weather-value-main.tex
