"""Application settings.

API keys are deliberately not settings: ``providers.yaml`` names the environment
variable each endpoint reads, and the key itself never lives in a config file.
"""

from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_DATA_DIR = Path("~/Snug")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SNUG_", env_file=".env", extra="ignore")

    data_dir: Path = DEFAULT_DATA_DIR
    log_level: str = "INFO"
    providers_path: Path | None = None
    poll_interval: float = Field(default=60.0, gt=0)  # seconds between batch polls

    @field_validator("data_dir", "providers_path")
    @classmethod
    def _expand_home(cls, value: Path | None) -> Path | None:
        return value.expanduser() if value is not None else None

    @field_validator("log_level")
    @classmethod
    def _upper_level(cls, value: str) -> str:
        return value.upper()

    @property
    def providers_file(self) -> Path:
        return self.providers_path or self.data_dir.expanduser() / "providers.yaml"

    @property
    def db_path(self) -> Path:
        return self.data_dir.expanduser() / "snug.db"

    @property
    def library_dir(self) -> Path:
        return self.data_dir.expanduser() / "library"


@lru_cache
def get_settings() -> Settings:
    # Export .env into os.environ so provider API keys named in providers.yaml
    # resolve the same way whether set in the shell or in .env.
    load_dotenv()
    return Settings()
