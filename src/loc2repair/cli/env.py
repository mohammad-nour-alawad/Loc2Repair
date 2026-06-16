from __future__ import annotations

import os

from .constants import REPO_ROOT


def provider_model_name(model_name: str) -> str:
    model = model_name.strip()
    if not model or "/" in model:
        return model
    provider = (
        os.environ.get("MSWEA_MODEL_PROVIDER")
        or os.environ.get("LLM_PROVIDER")
        or "openai"
    ).strip()
    if not provider:
        provider = "openai"
    return f"{provider}/{model}"


def load_env_from_repo_root() -> None:
    env_path = REPO_ROOT / ".env"
    if not env_path.exists():
        return
    try:
        lines = env_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return

    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not key:
            continue
        value = value.strip().strip("'").strip('"')
        os.environ.setdefault(key, value)


def normalize_loc_repair_env() -> None:
    os.environ.setdefault("MSWEA_CONFIGURED", "1")
    os.environ.setdefault("MSWEA_COST_TRACKING", "ignore_errors")

    if os.environ.get("LLM_API_KEY"):
        os.environ.setdefault("OPENAI_API_KEY", os.environ["LLM_API_KEY"])
    if os.environ.get("LLM_BASE_URL"):
        os.environ.setdefault("OPENAI_BASE_URL", os.environ["LLM_BASE_URL"])

    if os.environ.get("LOC_REPAIR_REPAIR_MODEL"):
        os.environ.setdefault("REPAIR_MODEL", os.environ["LOC_REPAIR_REPAIR_MODEL"])
    if os.environ.get("LOC_REPAIR_LOCALIZATION_MODEL"):
        os.environ.setdefault("LOCALIZATION_MODEL", os.environ["LOC_REPAIR_LOCALIZATION_MODEL"])

    if os.environ.get("LLM_MODEL"):
        os.environ.setdefault("REPAIR_MODEL", os.environ["LLM_MODEL"])
        os.environ.setdefault("LOCALIZATION_MODEL", os.environ["LLM_MODEL"])

    if os.environ.get("MSWEA_MODEL_NAME"):
        os.environ.setdefault("REPAIR_MODEL", os.environ["MSWEA_MODEL_NAME"])
        os.environ.setdefault("LOCALIZATION_MODEL", os.environ["MSWEA_MODEL_NAME"])

    for key in ("REPAIR_MODEL", "LOCALIZATION_MODEL", "MSWEA_MODEL_NAME"):
        raw = os.environ.get(key)
        if raw:
            os.environ[key] = provider_model_name(raw)

    if not os.environ.get("REPAIR_MODEL"):
        os.environ["REPAIR_MODEL"] = os.environ.get("MSWEA_MODEL_NAME") or os.environ.get("LLM_MODEL", "")
    if not os.environ.get("LOCALIZATION_MODEL"):
        os.environ["LOCALIZATION_MODEL"] = os.environ.get("MSWEA_MODEL_NAME") or os.environ.get("LLM_MODEL", "")
