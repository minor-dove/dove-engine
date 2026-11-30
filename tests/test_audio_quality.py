"""Speech output quality (loud, even, no aliasing) and noise-transcript filtering."""

import math
from array import array

from app.services.speech_service import clean_transcript
from app.voice.audio import normalize_speech, resample, rms


def _sine(freq, rate, secs=0.5, amp=3000):
    n = int(rate * secs)
    return array("h", (int(amp * math.sin(2 * math.pi * freq * i / rate)) for i in range(n))).tobytes()


def test_normalize_makes_quiet_speech_louder_and_never_clips():
    quiet = _sine(300, 16000, amp=1200)
    loud = normalize_speech(quiet)
    assert rms(loud) > 3 * rms(quiet)
    a = array("h"); a.frombytes(loud)
    assert max(map(abs, a)) <= 30000
    # already-loud audio is limited, not clipped
    hot = normalize_speech(_sine(300, 16000, amp=32000))
    b = array("h"); b.frombytes(hot)
    assert max(map(abs, b)) <= 30000


def test_normalize_gain_is_capped_and_silence_untouched():
    silence = array("h", [0] * 1000).tobytes()
    assert normalize_speech(silence) == silence
    near = array("h", [2] * 1000).tobytes()
    assert rms(normalize_speech(near)) <= 2 * 6.0 + 1  # max_gain 6x: noise floor is not blown up


def test_downsample_keeps_level_and_removes_alias():
    # 10 kHz tone at 24 kHz would alias to 6 kHz at 16 kHz with naive decimation; averaging attenuates it
    high = resample(_sine(10000, 24000), 24000, 16000)
    low = resample(_sine(500, 24000), 24000, 16000)
    assert rms(low) > 0.8 * rms(_sine(500, 16000))          # speech band keeps its level
    assert rms(high) < 0.6 * rms(low)                        # high band is attenuated
    assert abs(len(low) // 2 - 8000) <= 2


def test_noise_transcripts_are_not_answers():
    assert clean_transcript(".", 1.0) is None
    assert clean_transcript("...", 3.0) is None
    assert clean_transcript("you", 0.6) is None
    assert clean_transcript("Thank you.", 0.8) is None
    assert clean_transcript("Transcribe.", 3.0) is None and clean_transcript("[silence]", 3.0) is None
    assert clean_transcript("you", 2.5) == "you"                  # a longer clip is a real (if odd) answer
    assert clean_transcript("not much, a bit stressed", 2.0) == "not much, a bit stressed"


def test_vad_keeps_quiet_sentence_tail_with_hysteresis():
    import random
    from app.voice.vad import EnergyVAD, FRAME_MS
    rate = 16000
    n = rate * FRAME_MS // 1000
    rnd = random.Random(1)

    def frame(level):  # noise-like frame with the requested RMS
        return array("h", (int(rnd.gauss(0, level)) for _ in range(n))).tobytes()

    vad = EnergyVAD(rate=rate, silence_ms=1000, min_rms=350)
    for _ in range(50):                 # 1 s of mic noise at 280 -> start threshold ~700
        vad.feed(frame(280))
    assert not vad.started
    for _ in range(25):                 # loud speech
        vad.feed(frame(1500))
    assert vad.started
    for _ in range(60):                 # quiet tail (~500): below the start level, above noise -> still speech
        vad.feed(frame(500))
    assert not vad.done
    for _ in range(60):                 # back to noise only -> utterance ends
        vad.feed(frame(280))
    assert vad.done


# ---- TTS provider selection / fallback ------------------------------------------------------------------

def _tts_env(monkeypatch, provider="auto", gemini=True, groq=True, edge=False):
    from app.services import speech_service as sp
    monkeypatch.setattr(sp, "edge_available", lambda: edge)
    sp._provider_blocked_until.clear()
    monkeypatch.setattr(sp.settings, "TTS_PROVIDER", provider)
    monkeypatch.setattr(sp.settings, "GEMINI_API_KEY", "k" if gemini else None)
    monkeypatch.setattr(sp.settings, "GROQ_API_KEY", "gsk_real" if groq else None)
    return sp


def test_tts_order(monkeypatch):
    sp = _tts_env(monkeypatch)
    assert sp.tts_order() == ["gemini", "groq"]            # edge not installed -> skipped
    sp = _tts_env(monkeypatch, edge=True)
    assert sp.tts_order() == ["edge", "gemini", "groq"]    # auto: free no-key voice first
    sp = _tts_env(monkeypatch, provider="groq", edge=True)
    assert sp.tts_order() == ["groq", "edge", "gemini"]    # named provider leads, the rest are fallbacks
    monkeypatch.setattr(sp.settings, "TTS_FALLBACK", False)
    assert sp.tts_order() == ["groq"]                      # chain disabled: only that one
    monkeypatch.setattr(sp.settings, "TTS_FALLBACK", True)
    sp = _tts_env(monkeypatch, gemini=False, groq=False)
    assert sp.tts_order() == [] and sp.synthesize("hello") is None


def test_tts_falls_back_when_first_provider_fails(monkeypatch):
    sp = _tts_env(monkeypatch, edge=True)
    monkeypatch.setattr(sp, "_synthesize_edge", lambda t: None)            # e.g. offline
    monkeypatch.setattr(sp, "_synthesize_gemini", lambda t: None)          # e.g. 429
    tone = _sine(300, 16000, amp=1000)
    monkeypatch.setattr(sp, "_synthesize_groq", lambda t: tone)
    pcm, rate = sp.synthesize("hello")
    assert rate == 16000 and len(pcm) == len(tone) and rms(pcm) > rms(tone)   # normalised
    assert sp._provider_blocked_until["edge"] > sp.time.monotonic()           # failing providers cool down


def test_gemini_tts_parses_inline_audio(monkeypatch):
    import base64
    import httpx
    sp = _tts_env(monkeypatch)
    raw24 = _sine(400, 24000, secs=0.5)
    body = {"candidates": [{"content": {"parts": [{"inlineData": {
        "mimeType": "audio/L16;codec=pcm;rate=24000", "data": base64.b64encode(raw24).decode()}}]}}]}
    seen = {}

    def handler(req):
        seen["url"], seen["key"] = str(req.url), req.headers.get("x-goog-api-key")
        return httpx.Response(200, json=body)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(sp.http_pool, "get", lambda name="default": client)
    out = sp._synthesize_gemini("hello there")
    assert seen["key"] == "k" and "flash-lite-tts:generateContent" in seen["url"]
    assert abs(len(out) // 2 - 8000) <= 2                       # 24 kHz -> 16 kHz


def test_fallback_disabled_means_only_named_provider(monkeypatch):
    sp = _tts_env(monkeypatch, provider="gemini")
    monkeypatch.setattr(sp.settings, "TTS_FALLBACK", False)
    assert sp.tts_order() == ["gemini"]
    monkeypatch.setattr(sp, "_synthesize_gemini", lambda t: None)
    monkeypatch.setattr(sp, "_synthesize_groq", lambda t: (_ for _ in ()).throw(AssertionError("groq called")))
    assert sp.synthesize("hello") is None


def test_gemini_stt_silence_marker_and_text(monkeypatch):
    import httpx
    sp = _tts_env(monkeypatch)
    monkeypatch.setattr(sp.settings, "STT_PROVIDER", "gemini")
    replies = iter(["[silence]", "I felt okay this morning"])

    def handler(req):
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": next(replies)}]}}]})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(sp.http_pool, "get", lambda name="default": client)
    pcm = _sine(300, 16000, secs=2.0)
    assert sp.transcribe(pcm, 16000) is None
    assert sp.transcribe(pcm, 16000) == "I felt okay this morning"


def test_thinking_config_per_model_family():
    from app.services.llm_service import thinking_config
    assert thinking_config("gemini-2.5-flash") == {"thinkingBudget": 0}
    assert thinking_config("gemini-3.5-flash-lite") == {"thinkingLevel": "minimal"}


def test_tts_rotates_models_when_one_is_out_of_daily_quota(monkeypatch):
    import base64
    import httpx
    sp = _tts_env(monkeypatch, provider="gemini")
    sp._tts_blocked_until.clear()
    monkeypatch.setattr(sp.settings, "GEMINI_TTS_MODELS", "model-a,model-b")
    raw = _sine(400, 24000, secs=0.25)
    calls = []

    def handler(req):
        model = str(req.url).split("/models/")[1].split(":")[0]
        calls.append(model)
        if model == "model-a":
            return httpx.Response(429, json={"error": {"details": [
                {"violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]},
                {"retryDelay": "26230s"}]}})
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"inlineData": {
            "mimeType": "audio/L16;codec=pcm;rate=24000", "data": base64.b64encode(raw).decode()}}]}}]})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(sp.http_pool, "get", lambda name="default": client)
    assert sp._synthesize_gemini("hi") is not None
    assert calls == ["model-a", "model-b"]
    assert sp._tts_blocked_until["model-a"] > sp.time.monotonic() + 20000     # blocked until the daily reset
    calls.clear()
    assert sp._synthesize_gemini("again") is not None
    assert calls == ["model-b"]                                               # model-a is skipped, no wasted call
    sp._tts_blocked_until.clear()


def test_shape_utterance_fades_and_ends_in_silence():
    from app.voice.audio import shape_utterance
    pcm = _sine(300, 16000, secs=1.0, amp=20000)
    out = shape_utterance(pcm, 16000)
    a = array("h"); a.frombytes(out)
    assert abs(a[0]) < 50                                   # fade-in: starts at zero
    assert all(x == 0 for x in a[-16000 // 4:])             # last 250 ms is silence
    ramp = a[len(pcm) // 2 - 1000: len(pcm) // 2]           # fade-out region just before the silence tail is shrinking
    tail_fade = [abs(x) for x in a[len(pcm) // 2 - 1440: len(pcm) // 2]]
    assert max(tail_fade[-100:]) < max(tail_fade[:100])
    assert len(out) == len(pcm) + 2 * 4000


def test_gemini_wav_with_trailing_c2pa_chunk_is_not_played_as_audio(monkeypatch):
    """Regression for the 'buzz after every utterance': Gemini returns audio/wav = RIFF header + data chunk +
    a ~7.6 kB C2PA metadata chunk. Treating that as raw PCM plays the header as a click and the C2PA blob as
    loud noise at the end."""
    import base64
    import struct
    import httpx
    sp = _tts_env(monkeypatch, provider="gemini")
    sp._tts_blocked_until.clear()
    speech = _sine(300, 24000, secs=0.5, amp=6000)
    junk = bytes([0x7F, 0x55] * 3828)                       # loud garbage = the metadata blob
    fmt = struct.pack("<HHIIHH", 1, 1, 24000, 48000, 2, 16)
    wav = (b"RIFF" + struct.pack("<I", 4 + 8 + 16 + 8 + len(speech) + 8 + len(junk)) + b"WAVE"
           + b"fmt " + struct.pack("<I", 16) + fmt + b"data" + struct.pack("<I", len(speech)) + speech
           + b"C2PA" + struct.pack("<I", len(junk)) + junk)
    body = {"candidates": [{"content": {"parts": [{"inlineData": {
        "mimeType": "audio/wav", "data": base64.b64encode(wav).decode()}}]}}]}
    client = httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(200, json=body)))
    monkeypatch.setattr(sp.http_pool, "get", lambda name="default": client)
    out = sp._synthesize_gemini("hello")
    assert abs(len(out) // 2 - int(len(speech) / 2 * 16000 / 24000)) <= 2        # exactly the speech, nothing else
    from app.voice.audio import parse_audio, shape_utterance
    pcm, rate = parse_audio(wav)
    assert rate == 24000 and pcm == speech
    a = array("h"); a.frombytes(shape_utterance(out, 16000))
    assert a[0] == 0 and a[-1] == 0 and all(x == 0 for x in a[-16000 // 4:])


def test_shape_utterance_removes_dc_and_trims_trailing_noise():
    from app.voice.audio import shape_utterance
    speech = _sine(300, 16000, secs=0.5, amp=8000)
    a = array("h"); a.frombytes(speech)
    hiss = array("h", ((i * 7919) % 41 - 20 for i in range(16000)))                  # 1 s of quiet noise
    biased = array("h", (x + 3000 for x in (a + hiss))).tobytes()                    # constant DC on everything
    out = array("h"); out.frombytes(shape_utterance(biased, 16000))
    body = out[: 16000 // 2]
    assert abs(sum(body) / len(body)) < 200                 # DC gone
    assert len(out) < len(a) + 16000 * 0.5                  # the 1 s hiss tail was trimmed (only ~40 ms kept + 250 ms silence)
    assert out[-1] == 0
