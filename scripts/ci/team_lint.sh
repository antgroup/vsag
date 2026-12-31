#!/usr/bin/env bash
set -euo pipefail
: "${LINT_PATTERN:?Missing changed-source filter}"
source_filter=$(python3 -c 'import os, re; print("^" + re.escape(os.getcwd()) + r"/src/.*(?<!_test)\.cpp$")')
time -p ./scripts/linters/run-clang-tidy-20.sh -p build/ -use-color \
  -source-filter "$source_filter" -j 4 "$LINT_PATTERN"
