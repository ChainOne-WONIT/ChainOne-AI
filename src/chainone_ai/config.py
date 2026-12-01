"""환경변수(.env)와 YAML 설정을 한 곳에서 로드한다."""

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
CONFIG_DIR = ROOT_DIR / "configs"


class Settings(BaseSettings):
    """비밀값/환경별 값은 .env 로만 관리한다."""

    model_config = SettingsConfigDict(env_file=ROOT_DIR / ".env", extra="ignore")

    dart_api_key: str = ""
    anthropic_api_key: str = ""  # 비어 있으면 설명 문장을 규칙으로만 만든다
    database_url: str = f"sqlite:///{(DATA_DIR / 'chainone.db').as_posix()}"


@lru_cache
def get_settings() -> Settings:
    return Settings()


@lru_cache
def load_config(name: str = "default") -> dict[str, Any]:
    with open(CONFIG_DIR / f"{name}.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)
