#!/usr/bin/env bash
set -euo pipefail

IMAGE_TAG="${1:-llm-benchmarks-locrepair-sandbox:latest}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DOCKERFILE_PATH="${REPO_ROOT}/docker/sandbox.Dockerfile"

if ! command -v docker >/dev/null 2>&1; then
  echo "docker is required to build the sandbox image" >&2
  exit 127
fi

echo "[build] image=${IMAGE_TAG}"
BUILD_ARGS=()
if [[ -n "${PIP_INDEX_URL:-}" ]]; then
  BUILD_ARGS+=(--build-arg "PIP_INDEX_URL=${PIP_INDEX_URL}")
fi
if [[ -n "${PIP_EXTRA_INDEX_URL:-}" ]]; then
  BUILD_ARGS+=(--build-arg "PIP_EXTRA_INDEX_URL=${PIP_EXTRA_INDEX_URL}")
fi
if [[ -n "${PIP_TRUSTED_HOST:-}" ]]; then
  BUILD_ARGS+=(--build-arg "PIP_TRUSTED_HOST=${PIP_TRUSTED_HOST}")
fi
if [[ -n "${LOC2REPAIR_PIP_NO_DEPS:-}" ]]; then
  BUILD_ARGS+=(--build-arg "LOC2REPAIR_PIP_NO_DEPS=${LOC2REPAIR_PIP_NO_DEPS}")
fi

docker build \
  --file "${DOCKERFILE_PATH}" \
  --tag "${IMAGE_TAG}" \
  "${BUILD_ARGS[@]}" \
  "${REPO_ROOT}"
