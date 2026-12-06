from __future__ import annotations
import os
from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class Settings:
    api_key: str
    data_dir: Path
    max_sample_bytes: int = 25 * 1024 * 1024
    max_samples_per_voice: int = 20

def get_settings() -> Settings:
    return Settings(api_key=os.environ.get("LUMIVOICE_API_KEY", "").strip(), data_dir=Path(os.environ.get("LUMIVOICE_DATA_DIR", "./data/voices")).expanduser())
