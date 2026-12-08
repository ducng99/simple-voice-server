# Voice OpenAI Server

FastAPI server providing OpenAI-compatible STT and TTS endpoints.

## Features

- **STT**: Transcribe audio files using multiple speech recognition models
- **TTS**: Generate speech from text using Kokoro models
- OpenAI-compatible API endpoints
- Supports multiple audio formats (WAV, FLAC, PCM)
- Automatic model loading and caching

## Installation

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
# Install dependencies
uv sync

# Run the server
uv run python main.py
```

The server starts on port 8000 by default. Set `PORT` environment variable to change:

```bash
PORT=3000 uv run python main.py
```

## API Endpoints

### List Models

```
GET /v1/models
```

Returns available STT and TTS models.

### Transcribe Audio (STT)

```
POST /v1/audio/transcriptions
```

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `file` | file | required | Audio file to transcribe |
| `model` | string | `""` | Model ID (uses first available if empty) |
| `language` | string | `"en"` | Language code |
| `response_format` | string | `"json"` | Response format: `json` or `text` |

Example using curl:

```bash
curl -X POST http://localhost:8000/v1/audio/transcriptions \
  -F "file=@audio.wav" \
  -F "model=CohereLabs/cohere-transcribe-03-2026"
```

### Generate Speech (TTS)

```
POST /v1/audio/speech
```

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `input` | string | required | Text to synthesize |
| `model` | string | `""` | Model ID (uses first available if empty) |
| `voice` | string | `"af_heart"` | Voice to use |
| `response_format` | string | `"wav"` | Output format: `wav`, `flac`, or `pcm` |
| `speed` | float | `1.0` | Playback speed multiplier |

Example using curl:

```bash
curl -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"input":"Hello world","model":"hexgrad/Kokoro-82M"}' \
  --output speech.wav
```

## Available Models

### STT Models

- **Cohere**: `CohereLabs/cohere-transcribe-03-2026` — Cohere's speech recognition model
- **Cohere Transcribe 2 Nano**: `CohereLabs/cohere-transcribe-2.0-nano` — Cohere's 450M multilingual ASR model (14 languages, word timestamps, language detection); requires transformers ≥ 5.27
- **Fluid Speech**: `FluidVoice-Labs/fluid-speech-pro` — Fluid Voice speech recognition model
- **Qwen3 ASR**: `Qwen/Qwen3-ASR-1.7B-hf` — Qwen's multilingual speech recognition model
- **Underdog Bark**: `ConwayResearch/Underdog-Bark-3.0-Pro` — Parakeet-based speech recognition model

### TTS Models

- **Kokoro**: `hexgrad/Kokoro-82M` — High-quality text-to-speech model
- **Underdog Woof**: `ConwayResearch/Underdog-Woof` — Small CPU-only English text-to-speech model with `juno` and `mira` voices

## Development

```bash
# Install dev dependencies
uv sync

# Run linter
uv run ruff check .

# Format code
uv run ruff format .

# Run tests (when configured)
uv run pytest
```

See [AGENTS.md](AGENTS.md) for detailed code style guidelines and conventions.
