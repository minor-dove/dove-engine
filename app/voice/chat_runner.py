"""
Chat-mode voice runner: free, multi-turn conversation with Dove, opened by the device after a long touch-hold
(`hello.mode == "chat"`). Reuses VoiceSessionRunner.speak()/listen() and its STT/TTS/db plumbing.

Differences from the stress runner: no StressSession, never scored (`session_end` has score null, mode "chat"),
Dove greets first, ends on goodbye / 2 consecutive silences / ~12 turns. The transcript is stored as a
ConversationSession with trigger_type="voice_chat". Emits `face` frames and `thinking` (Contract A).
"""

import asyncio
import logging
import time
from typing import Dict, List, Optional

from starlette.concurrency import run_in_threadpool

from app.core.config import settings
from app.services.chat_service import MAX_TURNS, ChatService
from app.voice.runner import HELLO_TIMEOUT_S, VoiceSessionRunner

logger = logging.getLogger(__name__)

MAX_CONSECUTIVE_SILENCES = 2


class ChatRunner(VoiceSessionRunner):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._face: Optional[str] = None
        self.mode = "chat"          # so structured logs (VoiceSessionRunner.log) say mode=chat

    async def _set_face(self, face: Optional[str]) -> None:
        if face and face != self._face:
            self._face = face
            await self.t.send_json({"type": "face", "emotion": face})

    async def _end(self, conv_id: Optional[str]) -> None:
        if conv_id:
            await self._db(lambda db: ChatService.close_session(db, conv_id))
        await self.t.send_json({"type": "session_end", "score": None, "mode": "chat"})

    async def run(self) -> None:
        try:
            msg = await self.t.receive(HELLO_TIMEOUT_S)
        except asyncio.TimeoutError:
            msg = None
        if not msg or msg[0] != "json" or msg[1].get("type") != "hello":
            await self.t.send_json({"type": "error", "reason": "hello_required"})
            return
        dev = self.device_id
        if await self._privacy():
            logger.info("chat: device=%s mode=chat event=refused reason=privacy_mode", dev)
            await self.t.send_json({"type": "error", "reason": "privacy_mode"})
            return

        t_start = time.monotonic()
        conv_id: Optional[str] = None
        history: List[Dict[str, str]] = []
        silences = 0
        turn = 0
        reason = "disconnect"
        try:
            conv_id = await self._db(lambda db: ChatService.open_session(db, dev))
            self.session_id = conv_id
            logger.info("chat: device=%s mode=chat event=start conv=%s", dev, conv_id)

            greet = await self._db(lambda db: ChatService.greet(db, dev))
            await self._say(conv_id, history, greet["reply"], greet["face"])

            while True:
                if await self._privacy():
                    logger.info("chat: device=%s mode=chat event=privacy_abort", dev)
                    reason = "privacy"
                    await self._db(lambda db: ChatService.close_session(db, conv_id))
                    await self.t.send_json({"type": "error", "reason": "privacy_mode"})
                    return
                await self._set_face("curious")
                utterance = await self.listen()
                t_stt = time.monotonic()
                text = await run_in_threadpool(self.stt, utterance, settings.AUDIO_SAMPLE_RATE) if utterance else None
                text = (text or "").strip()
                stt_ms = (time.monotonic() - t_stt) * 1000
                if not text:
                    silences += 1
                    logger.info("chat: device=%s mode=chat turn=%d event=silence n=%d stt_ms=%d",
                                dev, turn, silences, stt_ms)
                    if silences >= MAX_CONSECUTIVE_SILENCES:
                        reason = "silence"
                        await self._say(conv_id, history,
                                        "I'll let you get on with things. Just hold my pad whenever you want to chat!",
                                        "sleepy")
                        break
                    await self._say(conv_id, history, "I'm still here, take your time. What's on your mind?",
                                    "curious")
                    continue
                silences = 0
                turn += 1
                await self.t.send_json({"type": "thinking"})
                await self._db(lambda db: ChatService.add_message(db, conv_id, "user", text))
                history.append({"role": "user", "content": text})
                t_llm = time.monotonic()
                res = await self._db(lambda db: ChatService.turn(db, dev, history, text, turn, self.publisher))
                logger.info("chat: device=%s mode=chat turn=%d stt_ms=%d llm_ms=%d user=%r",
                            dev, turn, stt_ms, (time.monotonic() - t_llm) * 1000, text[:80])
                await self._say(conv_id, history, res["reply"], res["face"])
                if res["end"] or turn >= MAX_TURNS:
                    reason = "goodbye" if res["end"] else "max_turns"
                    break
        except ConnectionError:
            logger.warning("chat: device=%s mode=chat event=disconnected", dev)
            if conv_id:
                await self._db(lambda db: ChatService.close_session(db, conv_id))
            return
        logger.info("chat: device=%s mode=chat event=end reason=%s turns=%d ms=%d",
                    dev, reason, turn, (time.monotonic() - t_start) * 1000)
        await self._end(conv_id)

    async def _say(self, conv_id: str, history: List[Dict[str, str]], text: str, face: str) -> None:
        """Set face, persist, speak (speak() returns after the device's speak_done)."""
        await self._set_face(face)
        history.append({"role": "assistant", "content": text})
        await self._db(lambda db: ChatService.add_message(db, conv_id, "assistant", text, face))
        await self.speak(text)
