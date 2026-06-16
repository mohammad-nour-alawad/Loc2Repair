FROM python:3.11-slim-bookworm

ARG PIP_INDEX_URL
ARG PIP_EXTRA_INDEX_URL
ARG PIP_TRUSTED_HOST
ARG LOC2REPAIR_PIP_NO_DEPS=0

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        git \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md /tmp/loc2repair/
COPY src /tmp/loc2repair/src
RUN export PIP_INDEX_URL="${PIP_INDEX_URL:-}" \
    && export PIP_EXTRA_INDEX_URL="${PIP_EXTRA_INDEX_URL:-}" \
    && export PIP_TRUSTED_HOST="${PIP_TRUSTED_HOST:-}" \
    && if [ "${LOC2REPAIR_PIP_NO_DEPS}" = "1" ]; then \
        pip install --no-cache-dir \
            "mini-swe-agent==1.17.5" \
            "platformdirs==4.9.4" \
            "pygments>=2.19.2,<3" \
            "python-dotenv>=1.0.1" \
            "requests>=2.31.0" \
            "typing_extensions>=4.15.0" \
        && \
        pip install --no-cache-dir --no-deps /tmp/loc2repair; \
    else \
        pip install --no-cache-dir /tmp/loc2repair; \
    fi \
    && rm -rf /tmp/loc2repair

RUN useradd --create-home --shell /bin/bash --uid 1000 --user-group sandbox \
    && mkdir -p /home/sandbox \
    && chown -R sandbox:sandbox /home/sandbox

USER sandbox
WORKDIR /home/sandbox
