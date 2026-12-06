from __future__ import annotations
from datetime import datetime
from pydantic import BaseModel

class SampleMetadata(BaseModel):
    filename: str
    stored_filename: str
    transcript: str
    content_type: str
    size_bytes: int

class VoiceProfile(BaseModel):
    voice_id: str
    name: str
    description: str = ""
    created_at: datetime
    samples: list[SampleMetadata]

class VoiceList(BaseModel):
    voices: list[VoiceProfile]
    count: int

class HealthResponse(BaseModel):
    status: str
    service: str
    speech_model: str = "not-configured"
    synthesis_ready: bool = False
