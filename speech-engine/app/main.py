
from __future__ import annotations

import hmac
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated

from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    UploadFile,
    status,
)
from fastapi.responses import Response
from pydantic import BaseModel, Field

from .config import get_settings
from .schemas import HealthResponse, VoiceList, VoiceProfile
from .storage import VoiceNotFound, VoiceStorage
from .speech import (
    SpeechProvider,
    SpeechProviderUnavailable,
    SpeechRequest,
    UnconfiguredSpeechProvider,
    PocketTTSProvider,
    Qwen3TTSProvider,
    create_speech_provider,
)


app = FastAPI(title="LumiVoice API", version="0.2.0")

speech_provider: SpeechProvider = create_speech_provider()


class SpeechInput(BaseModel):
    text: str = Field(min_length=1, max_length=5000)
    voice_id: str = Field(
        min_length=32,
        max_length=32,
        pattern=r"^[0-9a-f]{32}$",
    )


ALLOWED_EXTENSIONS = {
    ".wav",
    ".mp3",
    ".m4a",
    ".flac",
    ".ogg",
    ".webm",
}

ALLOWED_CONTENT_TYPES = {
    "audio/wav",
    "audio/x-wav",
    "audio/mpeg",
    "audio/mp3",
    "audio/mp4",
    "audio/x-m4a",
    "audio/flac",
    "audio/x-flac",
    "audio/ogg",
    "audio/webm",
    "application/octet-stream",
}


def custom_openapi():
    from fastapi.openapi.utils import get_openapi

    if app.openapi_schema:
        return app.openapi_schema

    schema = get_openapi(
        title=app.title,
        version=app.version,
        routes=app.routes,
        openapi_version="3.0.3",
    )

    body = schema["components"]["schemas"]["Body_create_voice_v1_voices_post"]

    body["properties"]["samples"] = {
        "type": "array",
        "title": "Samples",
        "description": "One or more clean voice recordings.",
        "items": {
            "type": "string",
            "format": "binary",
        },
    }

    app.openapi_schema = schema
    return app.openapi_schema


app.openapi = custom_openapi


def require_api_key(
    authorization: Annotated[str | None, Header()] = None,
) -> None:
    expected = get_settings().api_key

    if not expected:
        raise HTTPException(
            503,
            "LumiVoice API key is not configured on the server.",
        )

    scheme, _, supplied = (authorization or "").partition(" ")

    if (
        scheme.lower() != "bearer"
        or not supplied
        or not hmac.compare_digest(supplied, expected)
    ):
        raise HTTPException(
            401,
            "A valid LumiVoice bearer API key is required.",
            headers={"WWW-Authenticate": "Bearer"},
        )


def get_storage() -> VoiceStorage:
    return VoiceStorage(get_settings().data_dir)


@app.get("/v1/health", response_model=HealthResponse)
def health() -> HealthResponse:
    if isinstance(speech_provider, PocketTTSProvider):
        model_name = "pocket-tts"
    elif isinstance(speech_provider, Qwen3TTSProvider):
        model_name = "qwen3-tts"
    else:
        model_name = "not-configured"

    ready = (
        not isinstance(speech_provider, UnconfiguredSpeechProvider)
        and getattr(speech_provider, "_model", None) is not None
    )

    return HealthResponse(
        status="ok",
        service="lumivoice",
        speech_model=model_name,
        synthesis_ready=ready,
    )


@app.post(
    "/v1/voices",
    response_model=VoiceProfile,
    status_code=201,
    dependencies=[Depends(require_api_key)],
)
async def create_voice(
    name: Annotated[str, Form(min_length=1, max_length=80)],
    transcripts: Annotated[
        str,
        Form(
            description="JSON array of exact transcripts, one per uploaded sample."
        ),
    ],
    samples: Annotated[
        list[UploadFile],
        File(description="One or more clean voice recordings."),
    ],
    description: Annotated[str, Form(max_length=1000)] = "",
) -> VoiceProfile:

    settings = get_settings()

    if not name.strip():
        raise HTTPException(422, "Voice name cannot be blank.")

    if not samples or len(samples) > settings.max_samples_per_voice:
        raise HTTPException(
            422,
            f"Upload between 1 and {settings.max_samples_per_voice} samples.",
        )

    # Parse the transcript JSON. If the multipart client strips the
    # quotation marks, accept the plain transcript for a single sample.
    try:
        transcript_list = json.loads(transcripts)

    except json.JSONDecodeError:
        if len(samples) == 1:
            transcript_text = transcripts.strip()

            if transcript_text.startswith("[") and transcript_text.endswith("]"):
                transcript_text = transcript_text[1:-1].strip()

            transcript_list = [transcript_text]
        else:
            raise HTTPException(
                422,
                "transcripts must be a JSON array of exact sample transcripts.",
            )

    if (
        not isinstance(transcript_list, list)
        or len(transcript_list) != len(samples)
    ):
        raise HTTPException(
            422,
            "Provide exactly one transcript for each uploaded sample.",
        )

    if any(
        not isinstance(item, str) or not item.strip()
        for item in transcript_list
    ):
        raise HTTPException(
            422,
            "Every sample must have its exact, non-empty transcript.",
        )

    uploads = []
    content_types = []

    try:
        for upload in samples:
            filename = Path(upload.filename or "").name
            extension = Path(filename).suffix.lower()

            content_type = (
                upload.content_type or "application/octet-stream"
            ).lower()

            if extension not in ALLOWED_EXTENSIONS:
                raise HTTPException(
                    415,
                    f"Unsupported audio file extension: {extension or '(none)'}",
                )

            if content_type not in ALLOWED_CONTENT_TYPES:
                raise HTTPException(
                    415,
                    f"Unsupported audio content type: {content_type}",
                )

            payload = await upload.read(settings.max_sample_bytes + 1)

            if not payload:
                raise HTTPException(422, f"{filename} is empty.")

            if len(payload) > settings.max_sample_bytes:
                raise HTTPException(
                    413,
                    f"{filename} exceeds the 25 MB per-sample limit.",
                )

            uploads.append((filename, payload))
            content_types.append(content_type)

    finally:
        for upload in samples:
            await upload.close()

    return get_storage().create(
        {
            "name": name,
            "description": description,
            "transcripts": transcript_list,
            "content_types": content_types,
            "created_at": datetime.now(timezone.utc),
        },
        uploads,
    )


@app.get(
    "/v1/voices",
    response_model=VoiceList,
    dependencies=[Depends(require_api_key)],
)
def list_voices() -> VoiceList:
    voices = get_storage().list()
    return VoiceList(voices=voices, count=len(voices))


@app.get(
    "/v1/voices/{voice_id}",
    response_model=VoiceProfile,
    dependencies=[Depends(require_api_key)],
)
def get_voice(voice_id: str) -> VoiceProfile:
    try:
        return get_storage().get(voice_id)
    except VoiceNotFound:
        raise HTTPException(404, "Voice profile not found.")


@app.delete(
    "/v1/voices/{voice_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_api_key)],
)
def delete_voice(voice_id: str) -> None:
    try:
        get_storage().delete(voice_id)
    except VoiceNotFound:
        raise HTTPException(404, "Voice profile not found.")


@app.post("/v1/speech", dependencies=[Depends(require_api_key)])
def synthesize_speech(request: SpeechInput):
    try:
        profile = get_storage().get(request.voice_id)
    except VoiceNotFound:
        raise HTTPException(404, "Voice profile not found.")

    if not profile.samples:
        raise HTTPException(422, "This voice has no reference recordings.")

    sample = profile.samples[0]

    reference_audio = (
        get_settings().data_dir
        / request.voice_id
        / sample.stored_filename
    )

    try:
        result = speech_provider.synthesize(
            SpeechRequest(
                text=request.text.strip(),
                voice_id=request.voice_id,
                reference_audio=reference_audio,
                reference_text=sample.transcript,
            )
        )
    except SpeechProviderUnavailable as exc:
        raise HTTPException(503, str(exc))

    return Response(
        content=result.audio,
        media_type=result.media_type,
        headers={
            "Content-Disposition": f'inline; filename="{result.filename}"'
        },
    )
