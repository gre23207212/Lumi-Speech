from __future__ import annotations
import os
import shutil
import tempfile
from pathlib import Path
from uuid import uuid4
from .schemas import VoiceProfile

class VoiceNotFound(Exception):
    pass

class VoiceStorage:
    """File-backed private storage; data_dir must be outside the public web root."""
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _voice_dir(self, voice_id: str) -> Path:
        if len(voice_id) != 32 or any(c not in "0123456789abcdef" for c in voice_id):
            raise VoiceNotFound(voice_id)
        return self.root / voice_id

    def create(self, profile_data: dict, uploads: list[tuple[str, bytes]]) -> VoiceProfile:
        voice_id = uuid4().hex
        staging = Path(tempfile.mkdtemp(prefix=".voice-", dir=self.root))
        try:
            samples_dir = staging / "samples"
            samples_dir.mkdir()
            sample_records = []
            for index, (filename, payload) in enumerate(uploads, start=1):
                suffix = Path(filename).suffix.lower()
                stored_name = f"sample_{index:02d}{suffix}"
                with (samples_dir / stored_name).open("xb") as handle:
                    handle.write(payload)
                sample_records.append({
                    "filename": Path(filename).name,
                    "stored_filename": f"samples/{stored_name}",
                    "transcript": profile_data["transcripts"][index - 1].strip(),
                    "content_type": profile_data["content_types"][index - 1],
                    "size_bytes": len(payload),
                })
            profile = VoiceProfile(
                voice_id=voice_id,
                name=profile_data["name"].strip(),
                description=profile_data.get("description", "").strip(),
                created_at=profile_data["created_at"],
                samples=sample_records,
            )
            (staging / "profile.json").write_text(profile.model_dump_json(indent=2), encoding="utf-8")
            os.replace(staging, self._voice_dir(voice_id))
            return profile
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            raise

    def get(self, voice_id: str) -> VoiceProfile:
        metadata = self._voice_dir(voice_id) / "profile.json"
        if not metadata.is_file():
            raise VoiceNotFound(voice_id)
        return VoiceProfile.model_validate_json(metadata.read_text(encoding="utf-8"))

    def list(self) -> list[VoiceProfile]:
        profiles = []
        for directory in self.root.iterdir():
            if directory.is_dir() and len(directory.name) == 32:
                try:
                    profiles.append(self.get(directory.name))
                except (OSError, ValueError, VoiceNotFound):
                    continue
        return sorted(profiles, key=lambda item: item.created_at, reverse=True)

    def delete(self, voice_id: str) -> None:
        directory = self._voice_dir(voice_id)
        if not directory.is_dir():
            raise VoiceNotFound(voice_id)
        shutil.rmtree(directory)
