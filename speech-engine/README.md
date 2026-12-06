# LumiVoice speech engine

This persistent Python service is separate from LumiBrain. Brain providers generate response text; LumiVoice only converts text into audio.

## Model selection
Primary integration: Qwen3-TTS 12Hz 0.6B Base. The official Python API clones a voice from a reference recording and its exact transcript. Official project: https://github.com/QwenLM/Qwen3-TTS. The 0.6B model is a benchmark candidate, not a guarantee that it will fit or perform well on the target 8GB GPU.

Fallback candidate: Kyutai Pocket TTS (CPU-first), to compare if Qwen is too demanding.

## Install (Windows PowerShell)
Use Python 3.12 in a dedicated environment:
    py -3.12 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    pip install -e ".[dev,qwen]"

Install a CUDA-compatible PyTorch build using the official PyTorch selector for the installed NVIDIA driver/CUDA combination before running the model. FlashAttention is deliberately not enabled by default; validate Windows support and memory before considering it.

## Configure and run
    $env:LUMIVOICE_API_KEY = "use-a-long-random-secret-here"
    $env:LUMIVOICE_DATA_DIR = "$env:LOCALAPPDATA\LumiVoice\voices"
    $env:LUMIVOICE_TTS_PROVIDER = "qwen3"
    $env:LUMIVOICE_QWEN_MODEL = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
    $env:LUMIVOICE_TTS_DEVICE = "auto"
    $env:LUMIVOICE_TTS_LANGUAGE = "English"
    uvicorn app.main:app --host 127.0.0.1 --port 8765

The model loads on the first synthesis request and is reused. Device auto selects CUDA when PyTorch reports it available, otherwise CPU. The first run downloads weights from Hugging Face unless already cached.

## API
- POST /v1/voices saves reference samples and exact transcripts.
- GET /v1/voices lists profiles; GET /v1/voices/{voice_id} retrieves metadata; DELETE /v1/voices/{voice_id} deletes the profile and recordings.
- POST /v1/speech accepts JSON with text and voice_id, then returns WAV audio.
- All voice-management and synthesis endpoints require Authorization: Bearer LUMIVOICE_API_KEY.
- The first saved recording and its transcript are used as the Qwen reference pair. Multiple-reference selection and prompt caching can follow after voice-quality testing.

The service returns HTTP 503 if Qwen dependencies/model loading or synthesis fail; it never fabricates audio. It does not fine-tune model weights.

## Deployment and security
Vercel hosts the dashboard, not the long-running model process. The engine runs on the user's PC or another persistent host. Remote dashboard access requires a secure tunnel/reverse proxy. Do not expose an unauthenticated server publicly. Keep API keys server-side and out of browser JavaScript and Git.

## Validation status
The adapter and configuration are implemented but have not been installed or benchmarked on the target Windows PC. Validate Python/PyTorch/CUDA compatibility, memory, generation latency and voice similarity before switching Lumi away from ElevenLabs.


## Dashboard integration

The LumiVoice Studio dashboard calls its same-origin server endpoint at `/api/lumivoice`. That endpoint verifies the signed-in Supabase user before proxying to the speech engine. The service API key is read only by the server and is never sent to browser code.

Configure these **server-only Vercel Production environment variables** for the dashboard:

- `LUMIVOICE_ENGINE_URL`: the HTTPS base URL of the securely exposed speech-engine service (no trailing slash).
- `LUMIVOICE_API_KEY`: the exact same secret configured on the speech-engine host.

Do not use a localhost URL for the Vercel environment. The speech engine must be reachable from the Vercel server through a private/secured tunnel or a persistent host with HTTPS. Keep the engine's own bearer authentication enabled. Add both variables to the Production environment only, then redeploy Production from `main`.

The dashboard proxy supports health, listing profiles, creating profiles from multipart audio uploads, speech synthesis, and profile deletion. The browser sends its signed-in Supabase access token to the same-origin proxy; the proxy verifies it and adds the service key server-side.

Until the secure engine URL and matching key are configured, Studio will report the engine connection as unavailable. This is intentional and does not expose the API key.
