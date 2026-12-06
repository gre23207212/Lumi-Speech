
from __future__ import annotations

import io
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from scipy.io.wavfile import write as write_wav


@dataclass(frozen=True)
class SpeechRequest:
    text: str
    voice_id: str
    reference_audio: Path
    reference_text: str


@dataclass(frozen=True)
class SpeechResult:
    audio: bytes
    media_type: str = "audio/wav"
    filename: str = "speech.wav"


class SpeechProvider(Protocol):
    def synthesize(self, request: SpeechRequest) -> SpeechResult: ...


class SpeechProviderUnavailable(RuntimeError):
    pass


class UnconfiguredSpeechProvider:
    def synthesize(self, request: SpeechRequest) -> SpeechResult:
        raise SpeechProviderUnavailable("No speech model is configured.")


class PocketTTSProvider:
    """Lazy CPU-based Pocket TTS provider with voice cloning."""

    def __init__(self):
        self._model: Any | None = None
        self._lock = threading.Lock()
        self._synthesis_lock = threading.Lock()

    def _load_model(self):
        if self._model is not None:
            return self._model

        with self._lock:
            if self._model is not None:
                return self._model

            try:
                from pocket_tts import TTSModel
            except ImportError as exc:
                raise SpeechProviderUnavailable(
                    "Pocket TTS is missing. Install the pocket optional dependencies."
                ) from exc

            try:
                self._model = TTSModel.load_model()
            except Exception as exc:
                raise SpeechProviderUnavailable(
                    f"Could not load Pocket TTS: {exc}"
                ) from exc

        return self._model

    def synthesize(self, request: SpeechRequest) -> SpeechResult:
        if not request.reference_audio.is_file():
            raise SpeechProviderUnavailable(
                "The saved voice reference recording is missing."
            )

        if request.reference_audio.suffix.lower() != ".wav":
            raise SpeechProviderUnavailable(
                "Pocket TTS currently requires a WAV voice reference recording."
            )

        if not request.reference_text.strip():
            raise SpeechProviderUnavailable(
                "The saved voice reference transcript is empty."
            )

        if not request.text.strip():
            raise SpeechProviderUnavailable("Speech text cannot be empty.")

        try:
            with self._synthesis_lock:
                model = self._load_model()

                voice_state = model.get_state_for_audio_prompt(
                    request.reference_audio
                )

                audio = model.generate_audio(
                    voice_state,
                    request.text
                )

                waveform = np.asarray(
                    audio.detach().cpu().numpy(),
                    dtype=np.float32
                ).squeeze()

                if waveform.size == 0:
                    raise RuntimeError("Pocket TTS returned empty audio.")

                output = io.BytesIO()

                write_wav(
                    output,
                    model.sample_rate,
                    waveform
                )

                return SpeechResult(audio=output.getvalue())

        except SpeechProviderUnavailable:
            raise
        except Exception as exc:
            raise SpeechProviderUnavailable(
                f"Pocket TTS synthesis failed: {exc}"
            ) from exc


class Qwen3TTSProvider:
    """Lazy Qwen3-TTS Base adapter; loads once and reuses the model."""

    def __init__(self, model_id: str | None = None, device: str | None = None):
        self.model_id = model_id or os.environ.get(
            "LUMIVOICE_QWEN_MODEL",
            "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
        )
        self.device = device or os.environ.get("LUMIVOICE_TTS_DEVICE", "auto")
        self._model: Any | None = None
        self._lock = threading.Lock()

    def _load_model(self):
        if self._model is not None:
            return self._model

        with self._lock:
            if self._model is not None:
                return self._model

            try:
                import torch
                from qwen_tts import Qwen3TTSModel
            except ImportError as exc:
                raise SpeechProviderUnavailable(
                    "Qwen3-TTS dependencies are missing. "
                    "Install the qwen optional dependencies."
                ) from exc

            device = self.device
            if device == "auto":
                device = "cuda:0" if torch.cuda.is_available() else "cpu"

            dtype = torch.float16 if device.startswith("cuda") else torch.float32

            try:
                self._model = Qwen3TTSModel.from_pretrained(
                    self.model_id,
                    device_map=device,
                    dtype=dtype
                )
            except Exception as exc:
                raise SpeechProviderUnavailable(
                    f"Could not load Qwen3-TTS model '{self.model_id}': {exc}"
                ) from exc

        return self._model

    def synthesize(self, request: SpeechRequest) -> SpeechResult:
        if not request.reference_audio.is_file():
            raise SpeechProviderUnavailable(
                "The saved voice reference recording is missing."
            )

        if not request.reference_text.strip():
            raise SpeechProviderUnavailable(
                "The saved voice reference transcript is empty."
            )

        try:
            import soundfile as sf

            model = self._load_model()

            wavs, sample_rate = model.generate_voice_clone(
                text=request.text,
                language=os.environ.get("LUMIVOICE_TTS_LANGUAGE", "English"),
                ref_audio=str(request.reference_audio),
                ref_text=request.reference_text,
            )

            if not wavs:
                raise RuntimeError("The model returned no audio.")

            output = io.BytesIO()
            sf.write(
                output,
                np.asarray(wavs[0]),
                sample_rate,
                format="WAV"
            )

            return SpeechResult(audio=output.getvalue())

        except SpeechProviderUnavailable:
            raise
        except Exception as exc:
            raise SpeechProviderUnavailable(
                f"Qwen3-TTS synthesis failed: {exc}"
            ) from exc


def create_speech_provider() -> SpeechProvider:
    name = os.environ.get("LUMIVOICE_TTS_PROVIDER", "none").strip().lower()

    if name in {"pocket", "pocket-tts"}:
        return PocketTTSProvider()

    if name in {"qwen", "qwen3", "qwen3-tts"}:
        return Qwen3TTSProvider()

    return UnconfiguredSpeechProvider()
