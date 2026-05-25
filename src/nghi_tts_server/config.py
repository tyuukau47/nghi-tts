from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="NGHI_TTS_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "info"

    model_dir: Path = ROOT / "models"
    model_name: str = "ngocngan_epoch3999"
    use_cuda: bool = False

    normalize: bool = True
    enable_preprocessing: bool = True
    enable_transliteration: bool = True

    max_text_chars: int = Field(default=1200, ge=1)
    max_batch_items: int = Field(default=16, ge=1)
    request_timeout_sec: float = Field(default=30.0, gt=0)

    @field_validator("model_dir")
    @classmethod
    def expand_model_dir(cls, value: Path) -> Path:
        return value.expanduser().resolve()

    @property
    def model_path(self) -> Path:
        return self.model_dir / f"{self.model_name}.onnx"

    @property
    def config_path(self) -> Path:
        return self.model_dir / f"{self.model_name}.onnx.json"


@lru_cache
def get_settings() -> Settings:
    return Settings()
