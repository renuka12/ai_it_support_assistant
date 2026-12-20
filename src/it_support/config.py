"""Application settings, read from environment variables (and an optional .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]

LLM_MODES = ("auto", "openai", "rules")


def _env(name: str, default: str) -> str:
    """Read a text setting from the environment (or .env file); use the default if it's missing or blank."""
    value = os.getenv(name)
    return value.strip() if value and value.strip() else default


def _env_int(name: str, default: int) -> int:
    """Read a whole-number setting; fall back to the default if it's missing or not a number."""
    try:
        return int(_env(name, str(default)))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    """Read a decimal-number setting; fall back to the default if it's missing or not a number."""
    try:
        return float(_env(name, str(default)))
    except ValueError:
        return default


def _optional_float(name: str, default: float) -> float | None:
    """Read a decimal setting that can also be switched off."""
    value = _env(name, str(default))
    if value.lower() in {"none", "off", ""}:
        return None
    try:
        return float(value)
    except ValueError:
        return default


def _resolve(path_value: str) -> Path:
    """Turn a file path from the settings into a full path."""
    path = Path(path_value)
    return path if path.is_absolute() else PROJECT_ROOT / path


@dataclass(frozen=True)
class Settings:
    """All the adjustable settings of the application in one place."""

    organisation_name: str
    data_dir: Path
    employees_file: Path
    knowledge_base_file: Path
    system_status_file: Path
    seed_tickets_file: Path
    tickets_db_file: Path

    llm_mode: str
    openai_model: str
    llm_temperature: float | None
    llm_max_tokens: int
    llm_timeout_seconds: float

    kb_top_k: int
    kb_min_score: float
    ticket_id_prefix: str
    default_ticket_priority: str
    min_description_length: int
    employee_id_pattern: str
    history_window: int

    @property
    def llm_enabled(self) -> bool:
        """Decide whether the AI model (OpenAI) should be used."""
        if self.llm_mode == "rules":
            return False
        if self.llm_mode == "openai":
            return True
        # auto: use OpenAI only when an API key is configured.
        return bool(os.getenv("OPENAI_API_KEY"))


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load all settings (from the .env file and environment variables) and return them."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    data_dir = _resolve(_env("DATA_DIR", "data"))
    llm_mode = _env("LLM_MODE", "auto").lower()
    if llm_mode not in LLM_MODES:
        llm_mode = "auto"
    return Settings(
        organisation_name=_env("ORGANISATION_NAME", "Renix Tech Enterprise"),
        data_dir=data_dir,
        employees_file=data_dir / _env("EMPLOYEES_FILE", "employees.csv"),
        knowledge_base_file=data_dir / _env("KNOWLEDGE_BASE_FILE", "knowledge_base.json"),
        system_status_file=data_dir / _env("SYSTEM_STATUS_FILE", "system_status.json"),
        seed_tickets_file=data_dir / _env("SEED_TICKETS_FILE", "seed_tickets.json"),
        tickets_db_file=data_dir / _env("TICKETS_DB_FILE", "tickets.db"),
        llm_mode=llm_mode,
        openai_model=_env("OPENAI_MODEL", "gpt-4o-mini"),
        llm_temperature=_optional_float("LLM_TEMPERATURE", 0.2),
        llm_max_tokens=_env_int("LLM_MAX_TOKENS", 2000),
        llm_timeout_seconds=_env_float("LLM_TIMEOUT_SECONDS", 60.0),
        kb_top_k=_env_int("KB_TOP_K", 2),
        kb_min_score=_env_float("KB_MIN_SCORE", 1.0),
        ticket_id_prefix=_env("TICKET_ID_PREFIX", "TKT"),
        default_ticket_priority=_env("DEFAULT_TICKET_PRIORITY", "medium"),
        min_description_length=_env_int("MIN_DESCRIPTION_LENGTH", 10),
        employee_id_pattern=_env("EMPLOYEE_ID_PATTERN", r"EMP\d{4}"),
        history_window=_env_int("HISTORY_WINDOW", 8),
    )
