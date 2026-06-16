#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-python3}"
WHEELHOUSE_DIR="${1:-${REPO_ROOT}/wheelhouse}"
LOC2REPAIR_EXTRAS="${LOC2REPAIR_EXTRAS:-dev}"

mkdir -p "${WHEELHOUSE_DIR}"

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "python interpreter not found: ${PYTHON_BIN}" >&2
  exit 127
fi

LOC2REPAIR_TARGET="${REPO_ROOT}"
if [[ -n "${LOC2REPAIR_EXTRAS}" ]]; then
  LOC2REPAIR_TARGET="${REPO_ROOT}[${LOC2REPAIR_EXTRAS}]"
fi

echo "[wheelhouse] output=${WHEELHOUSE_DIR}"
echo "[wheelhouse] python=$(${PYTHON_BIN} -V 2>&1)"
echo "[wheelhouse] target=${LOC2REPAIR_TARGET}"

echo "[wheelhouse] downloading build deps"
"${PYTHON_BIN}" -m pip download --dest "${WHEELHOUSE_DIR}" "hatchling>=1.26.0" "editables~=0.3"

echo "[wheelhouse] downloading dependencies for local project target"
"${PYTHON_BIN}" -m pip download --dest "${WHEELHOUSE_DIR}" "${LOC2REPAIR_TARGET}"

echo "[wheelhouse] building wheels from downloaded sources if needed"
"${PYTHON_BIN}" -m pip wheel --wheel-dir "${WHEELHOUSE_DIR}" --no-deps "${REPO_ROOT}"
"${PYTHON_BIN}" -m pip wheel --wheel-dir "${WHEELHOUSE_DIR}" --no-deps "hatchling>=1.26.0" "editables~=0.3"

echo "[wheelhouse] done"
find "${WHEELHOUSE_DIR}" -maxdepth 1 -type f | wc -l | awk '{print "[wheelhouse] files=" $1}'
