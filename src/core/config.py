"""Typed environment settings for Project 06.1."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore", case_sensitive=False)

    app_env: str = Field(default="development")
    app_name: str = Field(default="Rubric-Aligned Essay Scoring & Bias Testing (Project 06.1)")
    app_version: str = Field(default="1.0.0")
    database_url: str = Field(default="sqlite:///./data/essay_scoring.db")
    hf_model_name: str = Field(default="prajjwal1/bert-tiny")
    # 512 = bert-tiny positional limit; the previous 256 default truncated the
    # tail of the median-length (401-word) ELLIPSE essay. Longer inputs are
    # still truncated by the tokenizer, now at the model's full context.
    max_seq_length: int = Field(default=512, ge=64, le=512)
    data_sample_dir: Path = Field(default=Path("data/sample"))
    artifacts_dir: Path = Field(default=Path("artifacts"))
    random_seed: int = Field(default=42)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
