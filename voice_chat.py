"""
voice_chat.py — Offline voice chatbot
MacBook Pro M4 Max · Gemma 4 31B (llama-server) · Kokoro TTS · mlx-whisper STT

Say the wake word (default: "Jarvis") to speak.
Say it again during playback to interrupt.
Ctrl-C to quit.
"""

from __future__ import annotations

import asyncio
import re
import threading
import time
from queue import Queue as SyncQueue

import numpy as np
import sounddevice as sd

from config import CONFIG
from listener import WakeWordListener
from stt import transcribe_audio
from llm import stream_llm_response, warmup_kv_cache
from tts import synthesise_speech, preload as preload_tts

_SAMPLE_RATE = 16000

# Hard splits: always break here
_HARD_SPLIT = re.compile(r"(?<=[.!?…])\s+")
# Soft splits: only when enough text has accumulated
_SOFT_SPLIT = re.compile(r"(?<=[,;:])\s+")
_SOFT_SPLIT_MIN_CHARS = 80


# ── Helpers ────────────────────────────────────────────────────────────────────

def _strip_wake_word(text: str) -> str:
    """
    Find the last occurrence of a wake word in the transcript and return
    everything after it. Handles Whisper sometimes repeating or mid-placing
    the wake word. Falls back to the original text if no wake word found.
    """
    lower = text.lower()
    best_idx = -1
    best_ww_len = 0
    for ww in sorted(CONFIG.get("wake_words", []), key=len, reverse=True):
        idx = lower.rfind(ww)  # last occurrence
        if idx != -1 and idx >= best_idx:
            best_idx = idx
            best_ww_len = len(ww)
    if best_idx != -1:
        return text[best_idx + best_ww_len:].strip(" .,!?")
    return text


def _wants_thinking(text: str) -> bool:
    lower = text.lower()
    return any(t in lower for t in CONFIG.get("thinking_triggers", []))


# ── Streaming TTS response ─────────────────────────────────────────────────────

async def respond_streaming(
    conversation_history: list[dict],
    thinking: bool = False,
    interrupt: threading.Event | None = None,
) -> str:
    """
    Stream LLM → sentence-boundary TTS → audio playback.
    If interrupt is set mid-playback, stops audio and cancels synthesis.
    Returns the portion of text generated before any interruption.
    """
    loop = asyncio.get_event_loop()
    audio_q: SyncQueue = SyncQueue()

    def _playback_thread() -> None:
        while True:
            item = audio_q.get()
            if item is None:
                break
            audio_out, sr_out = item
            sd.play(audio_out, samplerate=sr_out)
            while sd.get_stream().active:
                if interrupt and interrupt.is_set():
                    sd.stop()
                    # Drain remaining queued audio
                    while not audio_q.empty():
                        try:
                            audio_q.get_nowait()
                        except Exception:
                            pass
                    return
                time.sleep(0.02)

    pb = threading.Thread(target=_playback_thread, daemon=True)
    pb.start()

    buffer = ""
    full_text = ""
    synth_futures: list[asyncio.Future] = []

    t0 = time.time()
    thinking_active = False

    async for kind, chunk in stream_llm_response(conversation_history, thinking=thinking):
        if interrupt and interrupt.is_set():
            break

        if kind == "__thinking__":
            if not thinking_active:
                print("💭  Thinking...", end="", flush=True)
                thinking_active = True
            continue

        if thinking_active:
            print(f" ({time.time() - t0:.1f}s)\n🤖  ", end="", flush=True)
            thinking_active = False
        elif not full_text:
            print("🤖  ", end="", flush=True)

        full_text += chunk
        buffer += chunk
        print(chunk, end="", flush=True)

        while True:
            m = _HARD_SPLIT.search(buffer)
            if not m and len(buffer) >= _SOFT_SPLIT_MIN_CHARS:
                m = _SOFT_SPLIT.search(buffer)
            if not m:
                break
            chunk_text = buffer[: m.start() + 1].strip()
            buffer = buffer[m.end():]
            if chunk_text:
                synth_futures.append(
                    loop.run_in_executor(None, synthesise_speech, chunk_text)
                )

    if buffer.strip() and not (interrupt and interrupt.is_set()):
        synth_futures.append(
            loop.run_in_executor(None, synthesise_speech, buffer.strip())
        )

    print(f"\n   ({time.time() - t0:.1f}s)")

    for future in synth_futures:
        if interrupt and interrupt.is_set():
            future.cancel()
            continue
        try:
            audio_out, sr_out = await future
            audio_q.put((audio_out, sr_out))
        except asyncio.CancelledError:
            break

    audio_q.put(None)
    pb.join()

    return full_text


# ── Main conversation loop ─────────────────────────────────────────────────────

async def conversation_loop() -> None:
    loop = asyncio.get_event_loop()
    listener = WakeWordListener(loop)
    listener.start()

    conversation_history: list[dict] = []
    interrupt = threading.Event()
    wake_word = CONFIG.get("wake_words", ["Jarvis"])[0].title()

    print("=" * 60)
    print("  Voice Chat — Gemma 4 31B  ·  Kokoro TTS  ·  mlx-whisper")
    print(f"  Say '{wake_word}' to speak or interrupt  ·  Ctrl-C to quit")
    print("=" * 60)
    preload_tts()

    while True:
        print(f"\n👂  Listening for '{wake_word}'...")

        # Fire KV warmup while waiting for the user
        warmup_task = (
            asyncio.create_task(warmup_kv_cache(conversation_history))
            if conversation_history else None
        )

        # Wait for wake word detection
        audio = await listener.queue.get()

        # Re-transcribe at full quality
        print("💬  Transcribing...", end="", flush=True)
        t0 = time.time()
        user_text = await loop.run_in_executor(
            None, transcribe_audio, audio, _SAMPLE_RATE
        )
        print(f" ({time.time() - t0:.1f}s)")
        user_text = _strip_wake_word(user_text)

        # Wait briefly for warmup
        if warmup_task and not warmup_task.done():
            try:
                await asyncio.wait_for(asyncio.shield(warmup_task), timeout=1.0)
            except asyncio.TimeoutError:
                pass

        # Wake word only — wait for a follow-up utterance
        if not user_text.strip():
            print(f"👂  Go ahead...")
            try:
                audio2 = await asyncio.wait_for(listener.queue.get(), timeout=8.0)
                print("💬  Transcribing...", end="", flush=True)
                t0 = time.time()
                user_text = await loop.run_in_executor(
                    None, transcribe_audio, audio2, _SAMPLE_RATE
                )
                print(f" ({time.time() - t0:.1f}s)")
                user_text = _strip_wake_word(user_text)
            except asyncio.TimeoutError:
                print("  (timed out waiting for query)")
                continue

        if not user_text.strip():
            continue

        use_thinking = _wants_thinking(user_text)
        print(f"\n🧑  You: {user_text}{'  🧠' if use_thinking else ''}")

        conversation_history.append({"role": "user", "content": user_text})
        interrupt.clear()

        # Suppress listener echo during TTS if configured
        suppress = CONFIG.get("suppress_listener_during_tts", True)

        # Run response + concurrent interrupt watcher
        async def _watch_interrupt() -> None:
            detected = await listener.queue.get()
            interrupt.set()
            # Put audio back so next iteration picks it up
            await listener.queue.put(detected)

        if suppress:
            listener.suppress(True)

        respond_task = asyncio.create_task(
            respond_streaming(conversation_history, thinking=use_thinking, interrupt=interrupt)
        )
        watch_task = asyncio.create_task(_watch_interrupt())

        if suppress:
            # Re-enable listener once TTS starts (after first LLM token arrives)
            # Small delay lets the TTS get a head start before listening again
            async def _reenable():
                await asyncio.sleep(1.5)
                listener.suppress(False)
            asyncio.create_task(_reenable())

        done, pending = await asyncio.wait(
            [respond_task, watch_task],
            return_when=asyncio.FIRST_COMPLETED,
        )

        for task in pending:
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass

        listener.suppress(False)

        assistant_text = ""
        if not respond_task.cancelled():
            try:
                assistant_text = respond_task.result()
            except Exception:
                pass

        if assistant_text and not interrupt.is_set():
            conversation_history.append({"role": "assistant", "content": assistant_text})
        elif interrupt.is_set():
            print("\n⚡  Interrupted.")


def main() -> None:
    try:
        asyncio.run(conversation_loop())
    except KeyboardInterrupt:
        print("\n\n👋  Goodbye.")


if __name__ == "__main__":
    main()
