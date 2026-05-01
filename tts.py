"""
tts.py — Text-to-speech via kokoro-onnx.

Loads the model and voice pack once at import time (lazy).
Supports:
  - Single named voice:  "bm_george"
  - Blend dict:          {"bm_george": 0.6, "bm_daniel": 0.4}
  - Preset name:         "deep_british"  (defined in config.py)

Voice blending works by linearly interpolating the style embedding vectors.
This is how you approximate "famous person" voices — see README.md for workflow.
"""

from __future__ import annotations

import threading

import numpy as np

from config import CONFIG

_kokoro = None
_kokoro_lock = threading.Lock()


def _get_kokoro():
    global _kokoro
    if _kokoro is None:
        with _kokoro_lock:
            if _kokoro is None:
                from kokoro_onnx import Kokoro
                _kokoro = Kokoro("kokoro-v1.0.onnx", "voices-v1.0.bin")
    return _kokoro


def preload() -> None:
    """Pre-warm the TTS model at startup so first synthesis has no loading delay."""
    print("  [TTS] Loading Kokoro ONNX model...", end="", flush=True)
    _get_kokoro()
    print(" ready.")


def _resolve_voice(voice_config: str | dict) -> tuple[str, np.ndarray | None]:
    """
    Resolve voice_config into a (voice_name, optional_blended_style) tuple.

    Returns:
        (voice_name, None)          — single voice, let Kokoro handle it
        ("blend", blended_array)    — pre-blended style vector
    """
    # Check if it's a named preset
    if isinstance(voice_config, str):
        presets = CONFIG.get("voice_presets", {})
        if voice_config in presets:
            voice_config = presets[voice_config]
        else:
            # Plain single voice name
            return voice_config, None

    # It's a blend dict: {"bm_george": 0.6, "bm_daniel": 0.4}
    kokoro = _get_kokoro()
    blended = None

    for voice_name, weight in voice_config.items():
        # Access the internal style vector for this voice
        # kokoro-onnx exposes voices via the voices dict
        style = kokoro.get_voice_style(voice_name)      # shape: (1, 256) or similar
        weighted = style * weight
        blended = weighted if blended is None else blended + weighted

    return "blend", blended


def synthesise_speech(text: str) -> tuple[np.ndarray, int]:
    """
    Convert text to audio.

    Returns:
        (audio_array, sample_rate) — float32 numpy array, typically 24000 Hz
    """
    kokoro = _get_kokoro()
    voice_config = CONFIG["tts_voice"]
    speed = CONFIG["tts_speed"]

    voice_name, blended_style = _resolve_voice(voice_config)

    if blended_style is not None:
        # Use the blended style vector directly
        samples, sample_rate = kokoro.create(
            text,
            voice=blended_style,        # Pass the numpy array directly
            speed=speed,
            lang="en-gb",
        )
    else:
        samples, sample_rate = kokoro.create(
            text,
            voice=voice_name,
            speed=speed,
            lang="en-gb",
        )

    return samples.astype(np.float32), sample_rate
