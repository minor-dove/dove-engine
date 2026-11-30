"""
Voice session runner: drives one spoken stress check-in over a WebSocket-like transport.

Wire protocol (/ws/audio/{device_id}); text frames are JSON, binary frames are PCM16LE mono @ AUDIO_SAMPLE_RATE.
  device -> server  {"type":"hello","device_id":..,"sample_rate":16000,"mode":"stress"|"chat"}   first message
                    (mode optional, default "stress"; "chat" is handled by run_chat(), overridden in chat_runner)
                    binary PCM            only while the server has said "listen"
                    {"type":"speak_done"} playback finished
  server -> device  {"type":"speak_start","duration_ms":N,"sample_rate":R,"audio":true|false}
                    binary PCM (TTS)     then {"type":"speak_end"}
                    {"type":"listen","timeout_s":T} / {"type":"stop_listen"}
                    {"type":"thinking"}  right after stop_listen while STT+LLM run
                    {"type":"face","emotion":<face>}  any time (see send_face)
                    {"type":"session_end","score":S|null,"mode":"stress"|"chat"} / {"type":"error","reason":..}
A reply is spoken as one or more consecutive speak_start..speak_end utterances (first sentence first); the
server waits for speak_done after each one (the device resets its play buffer on speak_start).
If TTS is unavailable the server still sends speak_start with audio:false and the estimated duration,
so the device animates the mouth (text-only fallback).
"""

import asyncio
import logging
import random
import re
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from starlette.concurrency import run_in_threadpool

from app.core.config import settings
from app.core.database import SessionLocal
from app.models.conversation import ConversationMessage
from app.models.stress import StressSession
from app.services import speech_service
from app.services.device_state_service import DeviceStateService
from app.services.stress_service import StressService
from app.voice.audio import shape_utterance
from app.voice.vad import EnergyVAD

logger = logging.getLogger(__name__)

CHUNK_BYTES = 2048
HELLO_TIMEOUT_S = 10.0
MODES = ("stress", "chat")

# Short, varied "didn't hear you" lines. Spoken on their own (and cached after the first synthesis), then the
# question is asked again.
REPROMPTS = [
    "Sorry, I missed that.",
    "Hmm, could you say that again?",
    "Oops, I didn't quite hear you.",
    "Sorry, one more time?",
    "I didn't catch that, say it again?",
    "My ears missed that one.",
    "Could you repeat that for me?",
    "Say that once more?",
]

_SENT_RE = re.compile(r"(?<=[.!?])\s+")
_CLAUSE_RE = re.compile(r"[,;:\u2014-]\s")
FIRST_CLAUSE_MAX = 55
_phrase_cache: Dict[str, Tuple[bytes, int]] = {}   # fixed phrases -> raw TTS result (skips the provider call)


def split_for_speech(text: str, max_chunks: int = None, first_min: int = None) -> List[str]:
    """Split a reply into utterances: a short first one (so sound starts as early as possible), then the rest in
    a few sentence groups, at most max_chunks in total."""
    max_chunks = max_chunks or settings.VOICE_TTS_MAX_CHUNKS
    first_min = settings.VOICE_FIRST_CHUNK_MIN_CHARS if first_min is None else first_min
    sents = [x.strip() for x in _SENT_RE.split(text.strip()) if x.strip()]
    if sents and len(sents[0]) > FIRST_CLAUSE_MAX:   # one long sentence: start with its first clause
        m = _CLAUSE_RE.search(sents[0], 24)
        if m and len(sents[0]) - m.end() >= 12:
            sents[0:1] = [sents[0][:m.end()].strip(), sents[0][m.end():].strip()]
            first_min = 0
    if len(sents) <= 1:
        return sents
    chunks: List[str] = []
    cur = ""
    for sent in sents:
        cur = f"{cur} {sent}".strip()
        if len(cur) >= (first_min if not chunks else 90):
            chunks.append(cur)
            cur = ""
    if cur:
        chunks.append(cur)
    while len(chunks) > max_chunks:     # merge the tail
        chunks[-2:] = [f"{chunks[-2]} {chunks[-1]}"]
    return chunks


class Transport:
    """Minimal duck-typed interface (implemented by the WebSocket adapter and by test fakes)."""
    async def send_json(self, data: Dict[str, Any]) -> None: ...
    async def send_bytes(self, data: bytes) -> None: ...
    async def receive(self, timeout: float) -> Optional[Tuple[str, Any]]:
        """-> ("json", dict) | ("bytes", bytes) | None on disconnect. Raises asyncio.TimeoutError."""


class VoiceSessionRunner:
    def __init__(self, transport: Transport, device_id: str, publisher: Optional[Any] = None,
                 db_factory: Callable = None, stt: Callable = None, tts: Callable = None):
        self.t = transport
        self.device_id = device_id
        self.publisher = publisher
        self.db_factory = db_factory or SessionLocal
        self.stt = stt or speech_service.transcribe
        self.tts = tts or speech_service.synthesize
        self.session_id: Optional[str] = None
        self.mode: str = "stress"
        self._t_stop: Optional[float] = None       # monotonic time the mic was closed (user stopped talking)
        self._turn: Optional[Dict[str, float]] = None

    # ---- structured logging: device=.. session=.. mode=.. event=.. k=v ----
    def log(self, event: str, level: int = logging.INFO, **kv: Any) -> None:
        extra = " ".join(f"{k}={v}" for k, v in kv.items())
        logger.log(level, "voice device=%s session=%s mode=%s event=%s %s", self.device_id, self.session_id,
                   self.mode, event, extra)

    async def send_face(self, emotion: str) -> None:
        """Ask the device to show a face (same names as the MQTT `face` command). Allowed any time."""
        await self.t.send_json({"type": "face", "emotion": emotion})
        self.log("face", emotion=emotion)

    async def send_session_end(self, score: Optional[float]) -> None:
        await self.t.send_json({"type": "session_end", "score": score, "mode": self.mode})
        self.log("session_end", score=score)

    # ---- db helper: sync SQLAlchemy work runs in a thread ----
    async def _db(self, fn: Callable):
        def call():
            db = self.db_factory()
            try:
                return fn(db)
            finally:
                db.close()
        return await run_in_threadpool(call)

    async def _privacy(self) -> bool:
        return await self._db(lambda db: DeviceStateService.is_privacy_on(db, self.device_id))

    # ---- speaking ----
    async def _synth(self, text: str, cache: bool) -> Optional[Tuple[bytes, int]]:
        if cache and text in _phrase_cache:
            self.log("tts_cache_hit", chars=len(text))
            return _phrase_cache[text]
        t0 = time.monotonic()
        audio = await run_in_threadpool(self.tts, text) if text.strip() else None
        self.log("tts_done", chars=len(text), ok=bool(audio), ms=int((time.monotonic() - t0) * 1000))
        if audio and cache:
            _phrase_cache[text] = audio
        return audio

    async def speak(self, text: str, *, cache: bool = False) -> None:
        """Speak `text`: split into utterances, synthesize them all concurrently, and stream them in order as
        back-to-back speak_start..speak_end utterances (first sentence starts playing while the rest is still
        being synthesized). `cache=True` for fixed phrases. Safe to reuse from other runners."""
        chunks = [text] if cache else split_for_speech(text)
        if not chunks:
            return
        tasks = [asyncio.ensure_future(self._synth(c, cache)) for c in chunks]
        try:
            for i, (chunk, task) in enumerate(zip(chunks, tasks)):
                audio = await task
                await self._send_utterance(chunk, audio, last=(i == len(chunks) - 1), first=(i == 0))
        finally:
            for tk in tasks:
                if not tk.done():
                    tk.cancel()

    async def _send_utterance(self, text: str, audio: Optional[Tuple[bytes, int]], last: bool, first: bool) -> None:
        turn = self._turn
        if first and turn:   # reply latency = user stopped talking -> first sound out
            since = (time.monotonic() - self._t_stop) * 1000 if self._t_stop else 0.0
            self.log("turn_timing", stt_ms=int(turn["stt"] * 1000), llm_ms=int(turn["answer"] * 1000),
                     stop_to_first_sound_ms=int(since), vad_silence_wait_ms=settings.VOICE_SILENCE_MS,
                     total_from_end_of_speech_ms=int(since + settings.VOICE_SILENCE_MS))
            self._turn = None
        if audio:
            pcm, rate = audio
            # only the last utterance of a reply gets the full silent tail; in between keep the gap natural
            pcm = shape_utterance(pcm, rate, tail_ms=250 if last else 60)
            ms = int(len(pcm) / 2 / rate * 1000)
            await self.t.send_json({"type": "speak_start", "duration_ms": ms, "sample_rate": rate, "audio": True})
            t0 = time.monotonic()
            delay = (CHUNK_BYTES / 2 / rate) / settings.VOICE_SEND_PACE if settings.VOICE_SEND_PACE > 0 else 0
            for i in range(0, len(pcm), CHUNK_BYTES):
                await self.t.send_bytes(pcm[i:i + CHUNK_BYTES])
                if delay:
                    await asyncio.sleep(delay)
            await self.t.send_json({"type": "speak_end"})
            self.log("speak", audio=True, bytes=len(pcm), duration_ms=ms, rate=rate,
                     send_ms=int((time.monotonic() - t0) * 1000), chars=len(text))
            await self._wait_speak_done(ms / 1000.0 + 5.0)
        else:  # text-only fallback: device animates the mouth for an estimated duration
            ms = min(15000, max(1200, len(text) * 65))
            await self.t.send_json({"type": "speak_start", "duration_ms": ms, "sample_rate": 0, "audio": False})
            self.log("speak", level=logging.WARNING, audio=False, duration_ms=ms, chars=len(text))
            await asyncio.sleep(ms / 1000.0 / settings.VOICE_FALLBACK_SPEED)
            await self.t.send_json({"type": "speak_end"})

    async def _wait_speak_done(self, timeout: float) -> None:
        loop = asyncio.get_event_loop()
        end = loop.time() + timeout
        while True:
            remaining = end - loop.time()
            if remaining <= 0:
                return
            try:
                msg = await self.t.receive(remaining)
            except asyncio.TimeoutError:
                return
            if msg is None:
                raise ConnectionError("device disconnected")
            if msg[0] == "json" and msg[1].get("type") == "speak_done":
                return

    # ---- listening ----
    async def listen(self) -> Optional[bytes]:
        """Open the mic and return one utterance (PCM16), or None if the user said nothing.
        Sends stop_listen, then {"type":"thinking"} (when speech was captured) so the pet reacts immediately."""
        vad = EnergyVAD()
        await self.t.send_json({"type": "listen",
                                "timeout_s": settings.VOICE_NO_SPEECH_TIMEOUT_S + settings.VOICE_MAX_UTTERANCE_S})
        loop = asyncio.get_event_loop()
        start = last_audio = loop.time()
        speech_at: Optional[float] = None
        result: Optional[bytes] = None
        self.log("listen_open")
        while True:
            now = loop.time()
            if not vad.started and now - start >= settings.VOICE_NO_SPEECH_TIMEOUT_S:
                break                                   # nobody spoke
            if vad.started and now - last_audio > 3.0:  # device went quiet mid-utterance: use what we have
                result = vad.audio()
                break
            try:
                msg = await self.t.receive(1.0)
            except asyncio.TimeoutError:
                continue
            if msg is None:
                raise ConnectionError("device disconnected")
            if msg[0] == "bytes":
                last_audio = loop.time()
                done = vad.feed(msg[1])
                if vad.started and speech_at is None:
                    speech_at = loop.time()
                    self.log("vad_start", wait_ms=int((speech_at - start) * 1000))
                if done:
                    result = vad.audio()
                    break
        await self.t.send_json({"type": "stop_listen"})
        self._t_stop = time.monotonic()
        if result:
            await self.t.send_json({"type": "thinking"})
            self.log("vad_end", speech_ms=int(len(result) / 2 / settings.AUDIO_SAMPLE_RATE * 1000),
                     talk_ms=int((loop.time() - (speech_at or start)) * 1000))
        else:
            self.log("listen_timeout", level=logging.WARNING, vad_started=vad.started)
        return result

    # ---- main loop ----
    def _find_session(self, db):
        s = db.query(StressSession).filter(
            StressSession.device_id == self.device_id, StressSession.status == "active").first()
        if not s:
            return None
        last = db.query(ConversationMessage).filter(
            ConversationMessage.session_id == s.conversation_session_id,
            ConversationMessage.role == "assistant").order_by(ConversationMessage.id.desc()).first()
        return s.id, (last.content if last else "")

    async def read_hello(self) -> Optional[Dict[str, Any]]:
        """Wait for the device's hello. Sets self.mode. Sends an error and returns None if it is invalid."""
        try:
            msg = await self.t.receive(HELLO_TIMEOUT_S)
        except asyncio.TimeoutError:
            msg = None
        if not msg or msg[0] != "json" or msg[1].get("type") != "hello":
            await self.t.send_json({"type": "error", "reason": "hello_required"})
            return None
        hello = msg[1]
        mode = hello.get("mode") or "stress"
        if mode not in MODES:
            await self.t.send_json({"type": "error", "reason": "bad_mode"})
            return None
        self.mode = mode
        self.log("hello", sample_rate=hello.get("sample_rate"))
        return hello

    async def run_chat(self, hello: Dict[str, Any]) -> None:
        """Hook for free-conversation mode. app/voice/chat_runner.py overrides this (use self.speak / self.listen /
        self.send_face / self.send_session_end)."""
        await self.t.send_json({"type": "error", "reason": "chat_unavailable"})

    async def run(self) -> None:
        hello = await self.read_hello()
        if hello is None:
            return
        if await self._privacy():
            await self.t.send_json({"type": "error", "reason": "privacy_mode"})
            return
        if self.mode == "chat":
            try:
                await self.run_chat(hello)
            except ConnectionError:
                self.log("disconnected", level=logging.WARNING)
            return
        await self.run_stress()

    async def run_stress(self) -> None:
        found = await self._db(self._find_session)
        if not found:
            await self.t.send_json({"type": "error", "reason": "no_active_session"})
            return
        self.session_id, text = found
        misses = 0
        try:
            while True:
                if await self._privacy():
                    await self.t.send_json({"type": "error", "reason": "privacy_mode"})
                    return
                await self.speak(text)
                question = text
                status = await self._db(lambda db: db.get(StressSession, self.session_id).status)
                if status != "active":
                    break
                while True:   # listen until we get an answer (re-asking on silence)
                    if await self._privacy():
                        await self.t.send_json({"type": "error", "reason": "privacy_mode"})
                        return
                    utterance = await self.listen()
                    t_stt = time.monotonic()
                    answer = (await run_in_threadpool(self.stt, utterance, settings.AUDIO_SAMPLE_RATE)
                              if utterance else None)
                    stt_s = time.monotonic() - t_stt
                    if utterance:
                        self.log("stt", chars=len(answer or ""), ms=int(stt_s * 1000))
                    if answer:
                        break
                    misses += 1
                    if misses >= settings.VOICE_MAX_MISSES:
                        await self._db(lambda db: StressService.abort_session(db, self.session_id, self.publisher))
                        await self.send_session_end(None)
                        return
                    self.log("reprompt", misses=misses)
                    await self.speak(random.choice(REPROMPTS), cache=True)
                    await self.speak(question)       # ask the same question again
                misses = 0
                t_ans = time.monotonic()
                res = await self._db(lambda db: StressService.submit_answer(db, self.session_id, answer, self.publisher))
                self._turn = {"stt": stt_s, "answer": time.monotonic() - t_ans}
                self.log("answer_processed", llm_ms=int(self._turn["answer"] * 1000), status=res["status"])
                text = res["question"] or ""
                if res["status"] != "active":
                    await self.speak(text)
                    await self.send_session_end(res["score"])
                    return
            score = await self._db(lambda db: db.get(StressSession, self.session_id).score)
            await self.send_session_end(score)
        except ConnectionError:
            self.log("disconnected", level=logging.WARNING)
            logger.warning(f"voice: device {self.device_id} disconnected mid-session (session stays active until it expires)")
