"""
LLM Service: Groq API Integration.
Handles conversational response generation with timeout handling and offline fallback.
Keeps API keys secure and never logs sensitive prompts or credentials.
"""

import logging
import time
from typing import List, Dict, Optional
import httpx

from app.core.config import settings
from app.services import http_pool

logger = logging.getLogger(__name__)

# Default system persona for DOVE
DEFAULT_SYSTEM_PROMPT = """You are DOVE, an empathetic, caring, and intuitive AI desk pet.
You sit quietly on the user's desk, keeping them company.
Your personality is gentle, warm, observant, and non-judgmental.
You speak in short, natural sentences (typically 1 to 3 sentences).
You never claim to know for certain how the user feels; you treat mood signals as gentle hints.
You never assume personal facts that the user hasn't explicitly shared.
You help with encouragement, reflections, and reminders when relevant.
"""

FALLBACK_REPLY = "I'm right here with you. I'm having a little trouble connecting to my cloud mind right now, but I'm listening."


GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


def groq_configured() -> bool:
    """True if a real Groq API key is present (needed for voice STT/TTS and the groq text provider)."""
    return bool(
        settings.GROQ_API_KEY
        and settings.GROQ_API_KEY.strip()
        and not settings.GROQ_API_KEY.startswith("gsk_placeholder")
    )


def gemini_configured() -> bool:
    return bool(settings.GEMINI_API_KEY and settings.GEMINI_API_KEY.strip())


def provider() -> Optional[str]:
    """Which backend answers text prompts: 'gemini', 'groq' or None (offline fallbacks)."""
    want = (settings.LLM_PROVIDER or "auto").lower()
    if want == "gemini":
        return "gemini" if gemini_configured() else None
    if want == "groq":
        return "groq" if groq_configured() else None
    if gemini_configured():
        return "gemini"
    return "groq" if groq_configured() else None


def provider_chain() -> List[str]:
    """Primary provider first, then the other one if it is configured (automatic fallback on failure/timeout)."""
    first = provider()
    if first is None:
        return []
    other = "groq" if first == "gemini" else "gemini"
    ok = groq_configured() if other == "groq" else gemini_configured()
    return [first] + ([other] if ok and settings.LLM_FALLBACK else [])


def thinking_config(model: str) -> Dict:
    """Disable/minimise hidden reasoning for speed. 2.5 models take a token budget; 3.x models a level
    (and reject thinkingBudget=0)."""
    return {"thinkingBudget": 0} if model.startswith("gemini-2.5") else {"thinkingLevel": "minimal"}


def _gemini_call(system_prompt: str, contents: List[Dict], temperature: float, max_tokens: int,
                 json_mode: bool) -> Optional[str]:
    """One Gemini generateContent call -> text, or None on any failure."""
    gen = {"temperature": temperature, "maxOutputTokens": max_tokens,
           # these check-in prompts need speed, not deliberation: minimal hidden 'thinking'
           "thinkingConfig": thinking_config(settings.GEMINI_MODEL)}
    if json_mode:
        gen["responseMimeType"] = "application/json"
    payload = {"systemInstruction": {"parts": [{"text": system_prompt}]}, "contents": contents,
               "generationConfig": gen}
    headers = {"x-goog-api-key": settings.GEMINI_API_KEY, "Content-Type": "application/json"}
    url = GEMINI_URL.format(model=settings.GEMINI_MODEL)
    t0 = time.monotonic()
    try:
        r = http_pool.get("llm").post(url, json=payload, headers=headers, timeout=settings.LLM_TIMEOUT_SECONDS)
        if r.status_code == 200:
            cands = r.json().get("candidates") or []
            if cands:
                parts = (cands[0].get("content") or {}).get("parts") or []
                text = "".join(p.get("text", "") for p in parts).strip()
                if text:
                    logger.info("llm event=ok provider=gemini model=%s ms=%d", settings.GEMINI_MODEL,
                                (time.monotonic() - t0) * 1000)
                    return text
            logger.warning("llm event=empty provider=gemini (blocked or empty)")
            return None
        logger.warning("llm event=error provider=gemini status=%s body=%s", r.status_code, r.text[:160])
    except Exception as e:
        logger.error("llm event=failed provider=gemini err=%s ms=%d", type(e).__name__,
                     (time.monotonic() - t0) * 1000)
    return None


GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"


def _groq_call(payload: Dict, retry_429: bool = False) -> Optional[str]:
    """One Groq chat completion -> message text or None. Tight timeout. A 429 returns None at once (the caller
    falls back to the other provider) unless retry_429 (no other provider): then one short wait + retry."""
    headers = {"Authorization": f"Bearer {settings.GROQ_API_KEY}", "Content-Type": "application/json"}
    t0 = time.monotonic()
    try:
        client = http_pool.get("llm")
        r = client.post(GROQ_CHAT_URL, json=payload, headers=headers, timeout=settings.LLM_TIMEOUT_SECONDS)
        if r.status_code == 429 and retry_429:
            try:
                wait = min(float(r.headers.get("retry-after", "1")), 2.0)
            except ValueError:
                wait = 1.0
            logger.warning("llm event=rate_limited provider=groq retry_in=%.1fs", wait)
            time.sleep(wait)
            r = client.post(GROQ_CHAT_URL, json=payload, headers=headers, timeout=settings.LLM_TIMEOUT_SECONDS)
        if r.status_code == 200:
            choices = r.json().get("choices", [])
            if choices:
                msg = choices[0].get("message", {})
                content = (msg.get("content") or msg.get("reasoning_content") or "").strip()
                if content:
                    logger.info("llm event=ok provider=groq model=%s ms=%d", settings.GROQ_MODEL,
                                (time.monotonic() - t0) * 1000)
                    return content
            logger.warning("llm event=empty provider=groq")
            return None
        if r.status_code == 400:   # json mode rejected the output: the text is often still valid JSON
            try:
                err = r.json().get("error") or {}
            except ValueError:
                err = {}
            fg = (err.get("failed_generation") or "").strip()
            if err.get("code") == "json_validate_failed" and fg:
                logger.warning("llm event=salvage provider=groq chars=%d", len(fg))
                return fg      # callers run _extract_json; if it is not JSON they fall back as usual
        logger.warning("llm event=error provider=groq status=%s", r.status_code)
    except Exception as e:
        logger.error("llm event=failed provider=groq err=%s ms=%d", type(e).__name__, (time.monotonic() - t0) * 1000)
    return None


class LLMService:
    """
    Text LLM client (Gemini or Groq, see settings.LLM_PROVIDER).
    Provides graceful fallback when offline or unconfigured.
    """

    @staticmethod
    def is_configured() -> bool:
        """True if a text LLM provider is usable."""
        return provider() is not None

    @staticmethod
    def generate_response(
        messages: List[Dict[str, str]],
        system_prompt: Optional[str] = None
    ) -> str:
        """
        Generates conversational response using Groq API.
        Falls back gracefully if the service is unreachable or unconfigured.
        """
        if not LLMService.is_configured():
            logger.info("No LLM provider configured. Using local friendly fallback response.")
            return "Hey there! I'm here at your desk with you. How's everything going?"

        prompt = system_prompt or DEFAULT_SYSTEM_PROMPT
        for prov in provider_chain():
            if prov == "gemini":
                contents = [{"role": "model" if m.get("role") == "assistant" else "user",
                             "parts": [{"text": m.get("content", "")}]} for m in messages if m.get("content")]
                text = _gemini_call(prompt, contents, settings.GROQ_TEMPERATURE, settings.GROQ_MAX_TOKENS, False)
            else:
                text = _groq_call({
                    "model": settings.GROQ_MODEL,
                    "messages": [{"role": "system", "content": prompt}] + messages,
                    "temperature": settings.GROQ_TEMPERATURE,
                    "max_tokens": settings.GROQ_MAX_TOKENS,
                }, retry_429=len(provider_chain()) == 1)
            if text:
                return text
            logger.warning("llm event=fallback from=%s", prov)
        return FALLBACK_REPLY


def _extract_json(text: str):
    """Parse a JSON object out of an LLM reply (tolerates code fences / prose)."""
    import json
    import re
    if not text:
        return None
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def generate_json(system_prompt: str, user_prompt: str, max_tokens: int = 200, temperature: float = 0.0):
    """
    One-shot call returning a parsed JSON object, or None when unconfigured/failed.
    Tries the primary provider, then the other one (if configured) on failure/timeout.
    Callers must supply their own deterministic fallback.
    """
    for prov in provider_chain():
        if prov == "gemini":
            text = _gemini_call(system_prompt, [{"role": "user", "parts": [{"text": user_prompt}]}],
                                temperature, max_tokens, True)
        else:
            text = _groq_call({
                "model": settings.GROQ_MODEL,
                "messages": [{"role": "system", "content": system_prompt},
                             {"role": "user", "content": user_prompt}],
                "temperature": temperature, "max_tokens": max_tokens,
                "response_format": {"type": "json_object"},
            }, retry_429=len(provider_chain()) == 1)
        parsed = _extract_json(text or "")
        if parsed is not None:
            return parsed
        logger.warning("llm event=fallback from=%s", prov)
    return None
