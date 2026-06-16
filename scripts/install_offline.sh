#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-python3}"
WHEELHOUSE_DIR="${1:-${REPO_ROOT}/wheelhouse}"
INSTALL_MODE="${2:-editable}"
LOC2REPAIR_EXTRAS="${LOC2REPAIR_EXTRAS:-dev}"
SWEBENCH_SPEC="${SWEBENCH_SPEC:-swebench==4.1.0}"

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "python interpreter not found: ${PYTHON_BIN}" >&2
  exit 127
fi

if [[ ! -d "${WHEELHOUSE_DIR}" ]]; then
  echo "wheelhouse directory not found: ${WHEELHOUSE_DIR}" >&2
  exit 2
fi

if [[ "${INSTALL_MODE}" != "editable" && "${INSTALL_MODE}" != "standard" ]]; then
  echo "invalid install mode: ${INSTALL_MODE}" >&2
  echo "usage: $0 [wheelhouse_dir] [editable|standard]" >&2
  exit 2
fi

PIP_ARGS=(--no-index --find-links "${WHEELHOUSE_DIR}")
LOC2REPAIR_TARGET="${REPO_ROOT}"
if [[ -n "${LOC2REPAIR_EXTRAS}" ]]; then
  LOC2REPAIR_TARGET="${REPO_ROOT}[${LOC2REPAIR_EXTRAS}]"
fi

echo "[offline] wheelhouse=${WHEELHOUSE_DIR}"
echo "[offline] python=$(${PYTHON_BIN} -V 2>&1)"
echo "[offline] target=${LOC2REPAIR_TARGET}"
echo "[offline] swebench_spec=${SWEBENCH_SPEC}"

echo "[offline] preinstalling build deps"
"${PYTHON_BIN}" -m pip install "${PIP_ARGS[@]}" --upgrade --force-reinstall "hatchling>=1.26.0"
if [[ "${INSTALL_MODE}" == "editable" ]]; then
  "${PYTHON_BIN}" -m pip install "${PIP_ARGS[@]}" --upgrade --force-reinstall "editables~=0.3"
fi

echo "[offline] force-reinstalling swebench from wheelhouse"
"${PYTHON_BIN}" -m pip install "${PIP_ARGS[@]}" --upgrade --force-reinstall "${SWEBENCH_SPEC}"

if [[ "${INSTALL_MODE}" == "editable" ]]; then
  echo "[offline] installing local project in editable mode"
  "${PYTHON_BIN}" -m pip install "${PIP_ARGS[@]}" --upgrade --force-reinstall --no-build-isolation -e "${LOC2REPAIR_TARGET}"
else
  echo "[offline] installing local project in standard mode"
  "${PYTHON_BIN}" -m pip install "${PIP_ARGS[@]}" --upgrade --force-reinstall --no-build-isolation "${LOC2REPAIR_TARGET}"
fi

echo "[offline] verifying imports"
"${PYTHON_BIN}" - <<'PY'
import inspect
from pathlib import Path

import loc2repair
import swebench

pkg_root = Path(inspect.getfile(swebench)).parent
rust_py = pkg_root / "harness/constants/rust.py"
rust_text = rust_py.read_text(encoding="utf-8")
expects_fixtures = "_write_cargo_lock_script" in rust_text
fixtures_dir = Path(inspect.getfile(swebench)).parent / "harness/constants/fixtures"
if expects_fixtures and not fixtures_dir.exists():
    raise RuntimeError(f"missing fixtures directory in swebench install: {fixtures_dir}")

print("offline install check: ok")
print("loc2repair:", getattr(loc2repair, "__version__", "unknown"))
print("swebench:", swebench.__version__)
print("swebench expects fixtures:", expects_fixtures)
print("swebench fixtures dir:", fixtures_dir)
PY
