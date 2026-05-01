"""
listener.py — Always-on wake-word listener.

Pipeline:
  sounddevice (mic) → webrtcvad (speech/silence) → mlx-whisper tiny.en
  → keyword match → asyncio Queue (raw audio for main loop to re-transcribe)

The listener runs in a background thread so the main async loop stays free.
Call suppress(True) during TTS playback to avoid speaker echo triggering it.
"""

from __future__ import annotations

import asyncio
import queue
import threading

import numpy as np
import sounddevice as sd
import webrtcvad

from config import CONFIG

# webrtcvad requires fixed frame sizes at 16kHz: 10, 20, or 30ms
_RATE = 16000
_FRAME_MS = 30
_FRAME_SAMPLES = _RATE * _FRAME_MS // 1000          # 480 samples per frame
_MIN_SPEECH_FRAMES = 3                              # ~90ms minimum to bother transcribing
_SILENCE_FRAMES = int(1.5 * 1000 / _FRAME_MS)      # 1.5s silence → end of utterance


class WakeWordListener:
    """
    Background thread that detects wake words and puts raw audio into an
    asyncio Queue for the main loop to re-transcribe at full quality.
    """

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        self.queue: asyncio.Queue[np.ndarray] = asyncio.Queue()

        self._raw: queue.Queue[bytes] = queue.Queue()
        self._stop = threading.Event()
        self._suppressed = threading.Event()  # set = listener muted

        self._vad = webrtcvad.Vad(CONFIG.get("vad_aggressiveness", 2))
        self._wake_words: list[str] = [
            w.lower() for w in CONFIG.get("wake_words", ["jarvis", "hey jarvis"])
        ]
        # Longest wake word first so "hey jarvis" matches before "jarvis"
        self._wake_words.sort(key=len, reverse=True)

        self._thread = threading.Thread(target=self._run, daemon=True)

    # ── Public API ─────────────────────────────────────────────────────────────

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def suppress(self, muted: bool) -> None:
        """Mute/unmute detection (call with True during TTS to avoid echo)."""
        if muted:
            self._suppressed.set()
        else:
            self._suppressed.clear()

    # ── Audio callback (sounddevice thread) ────────────────────────────────────

    def _callback(self, indata: np.ndarray, frames: int, time, status) -> None:
        if self._suppressed.is_set():
            return
        pcm = (indata[:, 0] * 32767).astype(np.int16).tobytes()
        self._raw.put_nowait(pcm)

    # ── Processing thread ──────────────────────────────────────────────────────

    def _run(self) -> None:
        buf: list[bytes] = []
        speech_frames = 0
        silence_frames = 0
        in_speech = False

        with sd.InputStream(
            samplerate=_RATE,
            channels=1,
            dtype="float32",
            blocksize=_FRAME_SAMPLES,
            callback=self._callback,
        ):
            while not self._stop.is_set():
                try:
                    pcm = self._raw.get(timeout=0.1)
                except queue.Empty:
                    continue

                try:
                    is_speech = self._vad.is_speech(pcm, _RATE)
                except Exception:
                    continue

                if is_speech:
                    buf.append(pcm)
                    speech_frames += 1
                    silence_frames = 0
                    in_speech = True
                elif in_speech:
                    buf.append(pcm)
                    silence_frames += 1
                    if silence_frames >= _SILENCE_FRAMES:
                        if speech_frames >= _MIN_SPEECH_FRAMES:
                            audio = (
                                np.frombuffer(b"".join(buf), dtype=np.int16)
                                .astype(np.float32) / 32767.0
                            )
                            self._check(audio)
                        buf = []
                        speech_frames = 0
                        silence_frames = 0
                        in_speech = False

    def _check(self, audio: np.ndarray) -> None:
        """Transcribe and check for wake word; put audio in asyncio queue if found."""
        from stt import transcribe_audio

        result_text = transcribe_audio(audio, _RATE)
        text = result_text.strip().lower()
        if not text:
            return

        for wake_word in self._wake_words:
            if wake_word in text:
                asyncio.run_coroutine_threadsafe(
                    self.queue.put(audio), self._loop
                )
                return
