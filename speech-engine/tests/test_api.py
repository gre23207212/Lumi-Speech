from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health_reports_synthesis_not_ready():
    response = client.get("/v1/health")
    assert response.status_code == 200
    assert response.json()["synthesis_ready"] is False


def test_voice_routes_require_bearer_key(monkeypatch, tmp_path):
    monkeypatch.setenv("LUMIVOICE_API_KEY", "test-secret")
    monkeypatch.setenv("LUMIVOICE_DATA_DIR", str(tmp_path))
    response = client.get("/v1/voices")
    assert response.status_code == 401
    response = client.get("/v1/voices", headers={"Authorization": "Bearer wrong"})
    assert response.status_code == 401
    response = client.get("/v1/voices", headers={"Authorization": "Bearer test-secret"})
    assert response.status_code == 200
    assert response.json() == {"voices": [], "count": 0}


def test_create_voice_requires_matching_transcripts(monkeypatch, tmp_path):
    monkeypatch.setenv("LUMIVOICE_API_KEY", "test-secret")
    monkeypatch.setenv("LUMIVOICE_DATA_DIR", str(tmp_path))
    response = client.post(
        "/v1/voices",
        headers={"Authorization": "Bearer test-secret"},
        data={"name": "Lumi", "transcripts": "[]"},
        files=[("samples", ("lumi.wav", b"RIFFfake", "audio/wav"))],
    )
    assert response.status_code == 422
    assert "one transcript" in response.text


def test_create_list_get_delete_voice(monkeypatch, tmp_path):
    monkeypatch.setenv("LUMIVOICE_API_KEY", "test-secret")
    monkeypatch.setenv("LUMIVOICE_DATA_DIR", str(tmp_path))
    headers = {"Authorization": "Bearer test-secret"}
    created = client.post(
        "/v1/voices",
        headers=headers,
        data={"name": "Lumi", "transcripts": '["Hello there."]'},
        files=[("samples", ("lumi.wav", b"RIFFfake", "audio/wav"))],
    )
    assert created.status_code == 201, created.text
    voice_id = created.json()["voice_id"]
    assert len(voice_id) == 32
    assert client.get("/v1/voices", headers=headers).json()["count"] == 1
    assert client.get(f"/v1/voices/{voice_id}", headers=headers).status_code == 200
    assert client.delete(f"/v1/voices/{voice_id}", headers=headers).status_code == 204
    assert client.get(f"/v1/voices/{voice_id}", headers=headers).status_code == 404


def test_speech_endpoint_does_not_fake_audio_when_model_missing(monkeypatch, tmp_path):
    monkeypatch.setenv("LUMIVOICE_API_KEY", "test-secret")
    monkeypatch.setenv("LUMIVOICE_DATA_DIR", str(tmp_path))
    headers = {"Authorization": "Bearer test-secret"}
    created = client.post(
        "/v1/voices",
        headers=headers,
        data={"name": "Lumi", "transcripts": '["Hello there."]'},
        files=[("samples", ("lumi.wav", b"RIFFfake", "audio/wav"))],
    )
    voice_id = created.json()["voice_id"]
    response = client.post(
        "/v1/speech",
        headers=headers,
        json={"text": "Hello!", "voice_id": voice_id},
    )
    assert response.status_code == 503
    assert "No speech model is configured" in response.text


def test_speech_endpoint_rejects_unknown_voice(monkeypatch, tmp_path):
    monkeypatch.setenv("LUMIVOICE_API_KEY", "test-secret")
    monkeypatch.setenv("LUMIVOICE_DATA_DIR", str(tmp_path))
    response = client.post(
        "/v1/speech",
        headers={"Authorization": "Bearer test-secret"},
        json={"text": "Hello!", "voice_id": "0" * 32},
    )
    assert response.status_code == 404


def test_qwen_provider_requires_existing_reference_without_loading_model(tmp_path):
    from app.speech import Qwen3TTSProvider, SpeechProviderUnavailable, SpeechRequest
    provider = Qwen3TTSProvider(device="cpu")
    request = SpeechRequest(
        text="Hello there",
        voice_id="a" * 32,
        reference_audio=tmp_path / "missing.wav",
        reference_text="Hello",
    )
    try:
        provider.synthesize(request)
        assert False, "Expected missing reference audio to fail"
    except SpeechProviderUnavailable as exc:
        assert "reference recording is missing" in str(exc)


def test_provider_factory_is_disabled_by_default(monkeypatch):
    from app.speech import UnconfiguredSpeechProvider, create_speech_provider
    monkeypatch.delenv("LUMIVOICE_TTS_PROVIDER", raising=False)
    assert isinstance(create_speech_provider(), UnconfiguredSpeechProvider)


def test_provider_factory_selects_qwen_without_loading_weights(monkeypatch):
    from app.speech import Qwen3TTSProvider, create_speech_provider
    monkeypatch.setenv("LUMIVOICE_TTS_PROVIDER", "qwen3")
    provider = create_speech_provider()
    assert isinstance(provider, Qwen3TTSProvider)
    assert provider.model_id == "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
