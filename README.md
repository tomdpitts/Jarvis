# Voice Chat — Local Offline Voice Bot

**Stack:** Gemma 4 27B (Ollama) · faster-whisper STT · Kokoro TTS · sounddevice  
**Platform:** macOS M4 Max (64GB) — fully offline, no cloud calls

---

## Setup

### 1. Prerequisites

```bash
# Homebrew dependencies
brew install portaudio espeak-ng

# Python 3.11+ recommended (use uv or pyenv)
python -m venv .venv
source .venv/bin/activate
```

### 2. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 3. Kokoro model files

Download these two files and place them in this directory:

```bash
# Option A — wget
wget https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx
wget https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin

# Option B — curl
curl -LO https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx
curl -LO https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin
```

### 4. Ollama model

```bash
# Make sure Ollama is running
ollama serve  # (if not already running as a service)

# Pull the model (one-time, ~17GB download)
ollama pull gemma4:26b
```

### 5. Run

```bash
python voice_chat.py
```

Hold **SPACE** to record, release to send. Press **q + Enter** to quit.

---

## Configuration

All settings are in `config.py`. Key options:

| Setting | Default | Notes |
|---|---|---|
| `llm_model` | `gemma4:26b` | Any Ollama model tag |
| `whisper_model` | `base.en` | `tiny.en` is faster, `small.en` is more accurate |
| `tts_voice` | `bm_george` | See voice list below |
| `tts_speed` | `1.0` | 0.8 = slightly slower and clearer |
| `system_prompt` | British assistant | Edit personality here |

---

## Available British Male Voices

| Voice ID | Character |
|---|---|
| `bm_george` | Neutral, clear — best default |
| `bm_lewis` | Warmer, conversational |
| `bm_daniel` | Deeper, more authoritative |
| `bm_fable` | Storytelling quality, slight gravitas |

Change `tts_voice` in `config.py` to switch.

---

## Voice Blending — Approximating Famous Voices

Kokoro voices are style embeddings (256-dimensional vectors). You can linearly 
interpolate them to create hybrid voices. This is the foundation for approximating 
famous people's vocal character.

### Using built-in presets

In `config.py`, set `tts_voice` to a preset name:

```python
"tts_voice": "deep_british",   # 70% bm_daniel + 30% bm_george
"tts_voice": "warm_british",   # 60% bm_lewis  + 40% bm_george
"tts_voice": "storyteller",    # 80% bm_fable  + 20% bm_lewis
```

### Creating a custom blend

Pass a dict directly as `tts_voice` (weights should sum to ~1.0):

```python
"tts_voice": {"bm_fable": 0.5, "bm_daniel": 0.3, "bm_lewis": 0.2},
```

Or add a named preset to the `voice_presets` dict:

```python
"voice_presets": {
    "my_voice": {"bm_george": 0.4, "bm_fable": 0.4, "bm_daniel": 0.2},
}
```

### Roadmap: Custom voice cloning (famous people)

For truly distinctive voices, the path forward is:

1. **Gather reference audio** — 30–60 seconds of clean speech from the target person
2. **Fine-tune a voice embedding** using the Kokoro training pipeline (StyleTTS2-based)
3. **Load the custom `.bin` embedding** in `tts.py` via `kokoro.get_voice_style()`

Alternatively, **Chatterbox TTS** (MIT licence) supports zero-shot voice cloning 
from a few seconds of reference audio — swap it in as the TTS backend by 
replacing `tts.py`. The interface signature (`synthesise_speech(text)`) stays 
the same, making the swap easy.

---

## Faster STT on Apple Silicon (optional upgrade)

`faster-whisper` uses CPU on Mac (MPS not yet supported). For faster transcription,
swap to `mlx-whisper` which runs natively on the M4's Neural Engine:

```bash
pip install mlx-whisper
```

Then in `stt.py`, replace the `faster_whisper` import with:

```python
import mlx_whisper

result = mlx_whisper.transcribe(audio, path_or_hf_repo="mlx-community/whisper-base.en-mlx")
return result["text"].strip()
```

Expect ~3–5× faster transcription vs CPU faster-whisper on M4.

---

## Roadmap

- [ ] Wake word detection (openWakeWord) to replace push-to-talk
- [ ] Sentence-boundary streaming TTS (start playing first sentence while LLM still generating)
- [ ] ROS2 function calling tools (for Jetson/robot deployment)
- [ ] Silero VAD pre-filter to strip silence before STT
- [ ] Custom voice embedding fine-tuning

---

## Porting to Jetson Nano Super

The code is intentionally portable. Changes needed for Jetson deployment:

1. **STT:** Switch `whisper_device` to `"cuda"` and use WhisperTRT for 3× speedup
2. **LLM:** Same Ollama endpoint — Ollama runs identically on Jetson (JetPack 6)
3. **TTS:** Kokoro ONNX runs on CPU on Jetson (GPU VRAM reserved for LLM)
4. **Audio:** Change audio device index in sounddevice calls to match ReSpeaker USB array
5. **PTT:** Replace terminal keypress with a GPIO button press on the 40-pin header

All module interfaces (`transcribe_audio`, `stream_llm_response`, `synthesise_speech`) 
stay identical — only config and device selection changes.
