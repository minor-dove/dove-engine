"""
Application Configuration Module.
Loads environment variables and provides typed settings with Pydantic.
"""

from functools import lru_cache
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configuration settings for DOVE backend."""

    # Application settings
    APP_NAME: str = "DOVE Backend"
    APP_ENV: str = "development"
    DEBUG: bool = True
    PORT: int = 8000
    HOST: str = "0.0.0.0"

    # Database settings (PostgreSQL with pgvector or SQLite for local dev/testing)
    DATABASE_URL: str = "sqlite:///./dove_dev.db"

    # MQTT Broker settings (Mosquitto)
    MQTT_BROKER_HOST: str = "localhost"
    MQTT_BROKER_PORT: int = 1883
    MQTT_KEEPALIVE: int = 60
    MQTT_CLIENT_ID: str = "dove-backend-worker"
    MQTT_RECONNECT_DELAY_SECONDS: int = 5
    # Process roles. Single-process dev: leave both True. Docker: the worker keeps both True; the API runs
    # publish-only (MQTT_SUBSCRIBE=false, its own MQTT_CLIENT_ID) and RUN_SCHEDULER=false so sessions are
    # planned and events consumed exactly once.
    MQTT_SUBSCRIBE: bool = True
    RUN_SCHEDULER: bool = True

    # Groq LLM API settings
    # Text LLM provider: "gemini" | "groq" | "auto" (gemini when GEMINI_API_KEY is set, else groq).
    # STT/TTS (voice) still use Groq (GROQ_API_KEY) regardless of this setting.
    LLM_PROVIDER: str = "auto"
    GEMINI_API_KEY: Optional[str] = None
    # Free-tier TTS is ~10 requests/DAY per model, so several models are rotated: when one is out of quota the next is used.
    GEMINI_TTS_MODELS: str = "gemini-3.8-flash-lite-tts,gemini-3.8-flash-tts,gemini-3.1-flash-tts-preview,gemini-2.5-flash-preview-tts"
    GEMINI_TTS_MODEL: str = "gemini-3.8-flash-lite-tts"   # legacy single-model setting (used if GEMINI_TTS_MODELS is empty)
    GEMINI_TTS_VOICE: str = "Kore"
    STT_PROVIDER: str = "auto"                  # speech-to-text: auto = gemini when GEMINI_API_KEY is set, else groq
    GEMINI_STT_MODEL: str = "gemini-3.1-flash-lite"   # audio-capable model used for transcription
    TTS_PROVIDER: str = "auto"                  # preferred TTS: auto|edge|gemini|groq (see voice pipeline v2 below)
    GEMINI_MODEL: str = "gemini-3.5-flash-lite"   # fast, cheap tier (2.5-flash-lite is closed to new users); set GEMINI_MODEL to try another
    GROQ_API_KEY: Optional[str] = None
    GROQ_MODEL: str = "qwen/qwen3.8-27b"
    GROQ_TEMPERATURE: float = 0.7
    GROQ_MAX_TOKENS: int = 300
    GROQ_TIMEOUT_SECONDS: float = 25.0

    # Voice (WebSocket audio): 16-bit mono PCM both directions at AUDIO_SAMPLE_RATE
    AUDIO_SAMPLE_RATE: int = 16000
    GROQ_STT_MODEL: str = "whisper-large-v3-turbo"
    GROQ_TTS_MODEL: str = "canopylabs/orpheus-v1-english"
    GROQ_TTS_VOICE: str = "autumn"
    VOICE_SEND_PACE: float = 4.0               # TTS streamed at N x realtime (device applies TCP backpressure) (0 = as fast as possible)
    VOICE_FALLBACK_SPEED: float = 1.0          # text-only mouth timing speed-up (tests use a large value)
    VOICE_SILENCE_MS: int = 750                # end of utterance after this much silence (was 1100)
    VOICE_NO_SPEECH_TIMEOUT_S: float = 10.0
    VOICE_MAX_UTTERANCE_S: float = 20.0
    VOICE_VAD_MIN_RMS: int = 350               # int16 RMS floor for 'speech'
    VOICE_MAX_MISSES: int = 3                  # silent answers before the session is abandoned
    # --- voice pipeline v2 ---
    # TTS chain: the named provider is tried first, the rest follow (edge -> gemini -> groq -> text-only).
    # "auto" = edge, gemini, groq. Values: auto | edge | gemini | groq.
    EDGE_TTS_VOICE: str = "en-US-AvaNeural"    # warm, friendly US female; alternatives: en-US-AnaNeural (child-like), en-US-JennyNeural
    EDGE_TTS_RATE: str = "+6%"
    EDGE_TTS_PITCH: str = "+4Hz"
    TTS_TIMEOUT_S: float = 8.0                 # per provider attempt, then the next provider is tried
    TTS_FALLBACK: bool = True                  # False = only the named provider (no chain)
    VOICE_TTS_MAX_CHUNKS: int = 4              # reply is split into at most this many back-to-back utterances
    VOICE_FIRST_CHUNK_MIN_CHARS: int = 24      # tiny first sentences are merged so the first utterance isn't choppy
    LLM_TIMEOUT_SECONDS: float = 8.0           # text LLM calls (spoken turns must not stall); then the other provider
    LLM_FALLBACK: bool = True                  # fall back groq <-> gemini when the primary fails
    STT_TIMEOUT_S: float = 8.0

    # Long-term Memory & RAG settings
    EMBEDDING_PROVIDER: str = "local"
    EMBEDDING_DIMENSION: int = 384

    # Proactive Interaction Engine settings
    PROACTIVE_COOLDOWN_MINUTES: int = 30
    PROACTIVE_ENABLED_DEFAULT: bool = True
    QUIET_HOURS_START_DEFAULT: str = "22:00"
    QUIET_HOURS_END_DEFAULT: str = "07:00"
    USER_TIMEZONE_DEFAULT: str = "Asia/Kolkata"

    # Stress session planner (presence-based, min STRESS_DAILY_TARGET sessions/day)
    STRESS_DAILY_TARGET: int = 3
    STRESS_DAY_START: str = "09:00"            # local; first session slot opens here
    STRESS_DAY_END: str = "21:00"              # local; no sessions started after this
    STRESS_MIN_GAP_MINUTES: int = 120          # gap between completed sessions
    STRESS_CATCHUP_GAP_MINUTES: int = 20       # used when the day is running out of time
    STRESS_RETRY_MINUTES: int = 15             # wait after an unfinished attempt
    STRESS_ITEMS_PER_SESSION: int = 3          # scored questions per check-in (owner: only 3)
    STRESS_MAX_FOLLOWUPS: int = 0              # unscored conversational follow-ups per session (0 = pure Q&A)
    STRESS_FOLLOWUP_MIN_WORDS: int = 8         # only follow up when the answer had this much to react to
    STRESS_PRESENCE_SETTLE_SECONDS: int = 60   # user must be present this long first
    STRESS_SESSION_TIMEOUT_MINUTES: int = 10   # idle active session is closed
    STRESS_TURN_TIMEOUT_S: float = 3.0         # max wait for the single per-turn LLM call, then a pre-written line is spoken

    # Mood ingestion settings
    MOOD_MAX_EVENT_GAP_SECONDS: int = 150  # 2.5 minutes between events (device posts every 60s)
    MOOD_EVENT_MAX_AGE_SECONDS: int = 1800  # 30 minutes stale threshold

    # Scheduler settings
    SCHEDULER_CHECK_INTERVAL_SECONDS: int = 30

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )


@lru_cache()
def get_settings() -> Settings:
    """Return cached instance of application settings."""
    return Settings()


settings = get_settings()
