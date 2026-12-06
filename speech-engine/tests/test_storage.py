from datetime import datetime, timezone
from pathlib import Path
import pytest
from app.storage import VoiceNotFound, VoiceStorage

def profile_data():
    return {
        "name": "Lumi",
        "description": "Reference voice",
        "transcripts": ["Hello there."],
        "content_types": ["audio/wav"],
        "created_at": datetime.now(timezone.utc),
    }

def test_profile_and_audio_survive_storage_restart(tmp_path: Path):
    first = VoiceStorage(tmp_path)
    created = first.create(profile_data(), [("sample.wav", b"RIFFfake-audio")])
    second = VoiceStorage(tmp_path)
    loaded = second.get(created.voice_id)
    assert loaded.voice_id == created.voice_id
    assert loaded.samples[0].transcript == "Hello there."
    assert (tmp_path / created.voice_id / loaded.samples[0].stored_filename).read_bytes() == b"RIFFfake-audio"
    assert second.list()[0].voice_id == created.voice_id

def test_delete_removes_profile_and_audio(tmp_path: Path):
    storage = VoiceStorage(tmp_path)
    created = storage.create(profile_data(), [("sample.wav", b"audio")])
    storage.delete(created.voice_id)
    with pytest.raises(VoiceNotFound):
        storage.get(created.voice_id)

def test_invalid_voice_id_is_rejected(tmp_path: Path):
    storage = VoiceStorage(tmp_path)
    with pytest.raises(VoiceNotFound):
        storage.get("../outside")
