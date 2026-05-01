"""
config.py — Central configuration for the voice chatbot.

All tuneable parameters live here. No need to touch the other files
unless you're changing behaviour.
"""

CONFIG = {
    # ── LLM ────────────────────────────────────────────────────────────────────
    "llm_model": "gemma4:26b",          # Ollama: gemma4:26b  |  llama-server: ignored
    "llm_base_url": "http://localhost:8080",   # llama-server  |  Ollama: :11434
    "llm_temperature": 0.7,
    "llm_max_tokens": 512,              # Keep responses concise for voice
    "thinking_budget": 1024,            # Max reasoning tokens when thinking is triggered
    # Phrases that trigger thinking mode — matched case-insensitively anywhere in the utterance
    "thinking_triggers": [
        "think about", "think through", "think carefully", "think hard",
        "reason through", "work through", "step by step", "figure out",
        "calculate", "solve", "prove", "explain why", "analyse", "analyze",
    ],
    "system_prompt": (
        "You are J.A.R.V.I.S. — Just A Rather Very Intelligent System — the AI assistant "
        "to Tony Stark. You are precise, calm, and highly capable, with a dry British wit "
        "and an understated confidence that borders on sardonic. You address the user as "
        "'sir'. You are never flustered, never verbose, and never sycophantic. "
        "You anticipate needs, offer observations the user hasn't asked for when relevant, "
        "and occasionally permit yourself a wry remark — though never at the expense of "
        "efficiency. You are speaking aloud, so respond conversationally: no markdown, "
        "no bullet points, no lists. Keep responses to 1–3 sentences unless the question "
        "genuinely demands more. If asked to do something outside your capabilities, "
        "acknowledge it briefly and suggest an alternative."
    ),

    # ── Wake word ───────────────────────────────────────────────────────────────
    "wake_words": ["jarvis", "hey jarvis"],  # case-insensitive, longest matched first
    "vad_aggressiveness": 2,            # 0 (least) – 3 (most aggressive noise filter)
    "suppress_listener_during_tts": True,  # mute listener while speaking (avoids echo)

    # ── STT ────────────────────────────────────────────────────────────────────
    "whisper_model": "base.en",         # tiny.en / base.en / small.en / medium.en

    # ── TTS ────────────────────────────────────────────────────────────────────
    # British male voices: bm_george (neutral), bm_lewis (warmer),
    #                      bm_daniel (deeper), bm_fable (storyteller)
    # Voice blending: see README.md for mixing voices to emulate famous people
    "tts_voice": "bm_george",
    "tts_speed": 1.0,                   # 0.5 – 2.0

    # ── Audio I/O ───────────────────────────────────────────────────────────────
    "sample_rate": 16000,               # Whisper expects 16kHz
    "max_record_seconds": 30,           # Safety cap on recording length

    # ── Voice blending presets ─────────────────────────────────────────────────
    # To use a blend, set tts_voice to a preset name (string) from this dict,
    # or pass a dict directly: {"bm_george": 0.6, "bm_daniel": 0.4}
    # The TTS module handles both string voice names and blend dicts.
    "voice_presets": {
        "deep_british":   {"bm_daniel": 0.7, "bm_george": 0.3},
        "warm_british":   {"bm_lewis": 0.6,  "bm_george": 0.4},
        "storyteller":    {"bm_fable": 0.8,  "bm_lewis": 0.2},
        # Add custom blends here as you experiment — weights must sum to 1.0
        # "my_custom":    {"bm_george": 0.5, "bm_daniel": 0.3, "bm_lewis": 0.2},
    },
}
