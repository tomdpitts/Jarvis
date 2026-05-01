"""
stt.py — Speech-to-text via mlx-whisper (Apple Silicon Neural Engine).

mlx-whisper runs natively on the M-series Neural Engine via MLX, giving
3-5x faster transcription than CPU-based faster-whisper.

The model is downloaded from HuggingFace on first use and cached locally.
ModelHolder inside mlx-whisper keeps it in memory between calls.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from config import CONFIG

_HF_CACHE = Path.home() / ".cache" / "huggingface" / "hub"

# Maps config model names → (HF repo, local cache glob pattern)
_MLX_MODELS = {
    "tiny.en":   "mlx-community/whisper-tiny.en-mlx",
    "base.en":   "mlx-community/whisper-base.en-mlx",
    "small.en":  "mlx-community/whisper-small.en-mlx",
    "medium.en": "mlx-community/whisper-medium.en-mlx",
    "large-v3":  "mlx-community/whisper-large-v3-mlx",
}


def _repo() -> str:
    """Return local snapshot path if cached, otherwise the HF repo string."""
    model = CONFIG["whisper_model"]
    hf_repo = _MLX_MODELS.get(model, model)

    # e.g. models--mlx-community--whisper-base.en-mlx
    cache_dir = _HF_CACHE / ("models--" + hf_repo.replace("/", "--"))
    snapshots = sorted((cache_dir / "snapshots").iterdir()) if (cache_dir / "snapshots").exists() else []
    if snapshots:
        return str(snapshots[-1])   # newest snapshot

    return hf_repo  # fallback: let mlx-whisper download it


def transcribe_audio(audio: np.ndarray, sample_rate: int) -> str:
    """
    Transcribe a float32 numpy audio array to text.

    audio: shape (N,), float32, values in [-1, 1]
    sample_rate: should be 16000 (Whisper's native rate)
    """
    import mlx_whisper

    if sample_rate != 16000:
        import librosa
        audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=16000)

    result = mlx_whisper.transcribe(
        audio,
        path_or_hf_repo=_repo(),
        language="en",
        no_speech_threshold=0.6,
        condition_on_previous_text=False,  # Avoids hallucinations on short clips
    )

    return result["text"].strip()
