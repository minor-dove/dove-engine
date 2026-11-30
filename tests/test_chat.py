"""Chat mode (free conversation + voice tasks) and Contract B task/touch MQTT. LLM/STT/TTS are faked."""

import asyncio
import json
from datetime import datetime, timedelta, timezone

import pytest

from app.core.config import settings
from app.models.conversation import ConversationSession
from app.models.stress import StressSession
from app.mqtt import handlers
from app.schemas.task import TaskCreate
from app.services import llm_service, speech_service
from app.services.chat_service import GOODBYE_RE, ChatService, is_goodbye, match_task, parse_due
from app.services.device_state_service import DeviceStateService
from app.services.task_service import TaskService
from app.voice.chat_runner import ChatRunner
from tests.test_voice import DEV, RATE, FakeDevice, fake_tts, silence, tone


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(settings, "VOICE_SEND_PACE", 0)
    monkeypatch.setattr(settings, "VOICE_NO_SPEECH_TIMEOUT_S", 0.3)
    monkeypatch.setattr(llm_service, "provider", lambda: "groq")


def script_llm(monkeypatch, outputs):
    """generate_json returns the scripted dicts in order (the last repeats)."""
    calls = []

    def fake(system, user, max_tokens=200, temperature=0.0):
        calls.append({"system": system, "user": user})
        return outputs[min(len(calls) - 1, len(outputs) - 1)]
    monkeypatch.setattr(llm_service, "generate_json", fake)
    return calls


def chat_device(**kw):
    d = FakeDevice(**kw)
    d.inbox = asyncio.Queue()
    d.inbox.put_nowait(("json", {"type": "hello", "device_id": DEV, "sample_rate": RATE, "mode": "chat"}))
    return d


def runner(db_session, dev, stt, publisher=None):
    class _Shared:
        def __getattr__(self, n):
            return getattr(db_session, n)

        def close(self):
            pass
    return ChatRunner(dev, DEV, publisher=publisher, db_factory=lambda: _Shared(), stt=stt, tts=fake_tts)


class Pub:
    def __init__(self):
        self.cmds = []

    def publish_command(self, device_id, command, payload):
        self.cmds.append((device_id, command, payload))
        return True


def types(dev):
    return [m["type"] for m in dev.sent]


# ---------------------------------------------------------------- conversation flow
def test_chat_creates_task_and_ends_on_goodbye(db_session, monkeypatch):
    calls = script_llm(monkeypatch, [
        {"reply": "Hi hi! I kept your chair warm. What's up?", "face": "happy", "end": False, "action": None},
        {"reply": "Got it, call mom at 6. I'll remember!", "face": "happy", "end": False,
         "action": {"type": "create_task", "title": "Call mom", "due": "2026-12-01T18:00:00+05:30"}},
        {"reply": "Bye! Go be wonderful.", "face": "happy", "end": True, "action": None},
    ])
    said = iter(["remind me to call mom at 6", "ok bye dove"])
    pub = Pub()
    dev = chat_device()
    asyncio.run(runner(db_session, dev, lambda p, r: next(said), pub).run())

    assert dev.sent[-1] == {"type": "session_end", "score": None, "mode": "chat"}
    assert "thinking" in types(dev) and {"type": "face", "emotion": "happy"} in dev.sent
    assert types(dev).count("listen") == 2
    assert db_session.query(StressSession).count() == 0            # never a stress session

    conv = db_session.query(ConversationSession).one()
    assert conv.trigger_type == "voice_chat" and conv.is_active is False and conv.ended_at is not None
    assert [m.role for m in conv.messages] == ["assistant", "user", "assistant", "user", "assistant"]

    tasks = TaskService.list_tasks(db_session, status="pending")
    assert [t.title for t in tasks] == ["Call mom"]
    upd = [c for c in pub.cmds if c[1] == "tasks_update"]
    assert upd and upd[-1][2] == {"tasks": [{"id": str(tasks[0].id), "title": "Call mom", "due": "18:00"}], "count": 1}
    assert "Open tasks" in calls[1]["system"] and "call mom" in calls[1]["user"]


def test_list_and_complete_by_voice(db_session, monkeypatch):
    TaskService.create_task(db_session, TaskCreate(title="Buy milk"))
    TaskService.create_task(db_session, TaskCreate(title="Call mom"))
    script_llm(monkeypatch, [
        {"reply": "Hey!", "face": "happy"},
        {"reply": "You have buy milk and call mom.", "action": {"type": "list_tasks"}},
        {"reply": "Nice, milk is done!", "action": {"type": "complete_task", "match": "the milk"}},
        {"reply": "Hmm.", "action": {"type": "complete_task", "match": "skydiving"}},
        {"reply": "Bye!", "end": True},
    ])
    said = iter(["what are my tasks", "I bought the milk", "done with skydiving", "bye"])
    pub = Pub()
    dev = chat_device()
    asyncio.run(runner(db_session, dev, lambda p, r: next(said), pub).run())
    open_titles = [t.title for t in TaskService.list_tasks(db_session, status="pending")]
    assert open_titles == ["Call mom"]
    assert len([c for c in pub.cmds if c[1] == "tasks_update"]) == 1   # only the completion changed tasks
    spoken_count = types(dev).count("speak_start")
    assert spoken_count == 5


def test_privacy_refuses_chat(db_session):
    DeviceStateService.set_privacy(db_session, DEV, True)
    dev = chat_device()
    asyncio.run(runner(db_session, dev, lambda p, r: "x").run())
    assert dev.sent == [{"type": "error", "reason": "privacy_mode"}]
    assert db_session.query(ConversationSession).count() == 0


def test_two_silences_end_chat(db_session, monkeypatch):
    script_llm(monkeypatch, [None])      # LLM down: canned greeting still works
    dev = chat_device(answers=False)
    asyncio.run(runner(db_session, dev, lambda p, r: None).run())
    assert dev.sent[-1] == {"type": "session_end", "score": None, "mode": "chat"}
    assert types(dev).count("listen") == 2
    assert db_session.query(ConversationSession).one().is_active is False


def test_max_turns_wraps_up(db_session, monkeypatch):
    script_llm(monkeypatch, [{"reply": "Tell me more!", "face": "curious", "end": False}])
    dev = chat_device()
    asyncio.run(runner(db_session, dev, lambda p, r: "blah blah").run())
    assert dev.sent[-1]["type"] == "session_end"
    assert types(dev).count("listen") == 12


def test_llm_down_fallback_still_sociable_and_ends_on_goodbye(db_session, monkeypatch):
    script_llm(monkeypatch, [None])
    said = iter(["how are you", "goodbye"])
    dev = chat_device()
    asyncio.run(runner(db_session, dev, lambda p, r: next(said)).run())
    assert dev.sent[-1]["mode"] == "chat" and types(dev).count("listen") == 2


def test_hello_required(db_session):
    dev = chat_device()
    dev.inbox = asyncio.Queue()
    dev.inbox.put_nowait(("json", {"type": "nope"}))
    asyncio.run(runner(db_session, dev, lambda p, r: "x").run())
    assert dev.sent[0]["reason"] == "hello_required"


# ---------------------------------------------------------------- helpers
def test_goodbye_detection():
    for t in ("ok bye", "Good night Dove", "that's all", "gotta go now", "see you later"):
        assert is_goodbye(t), t
    for t in ("remind me to buy a bye-bye gift for later", "how are you", "I had a good day"):
        assert not is_goodbye(t) or t.startswith("remind"), t
    assert GOODBYE_RE


def test_parse_due_and_match(db_session):
    from zoneinfo import ZoneInfo
    tz = ZoneInfo("Asia/Kolkata")
    assert parse_due("2026-12-01T18:00:00", tz) == datetime(2026, 12, 1, 12, 30, tzinfo=timezone.utc)
    assert parse_due("2026-12-01T18:00:00+05:30", tz) == datetime(2026, 12, 1, 12, 30, tzinfo=timezone.utc)
    assert parse_due(None, tz) is None and parse_due("tomorrow", tz) is None
    a = TaskService.create_task(db_session, TaskCreate(title="Submit the report"))
    b = TaskService.create_task(db_session, TaskCreate(title="Buy milk"))
    assert match_task([a, b], "report") is a and match_task([a, b], "milk") is b
    assert match_task([a, b], "skydiving") is None


def test_greeting_fallback_when_llm_down(db_session, monkeypatch):
    script_llm(monkeypatch, [None])
    g = ChatService.greet(db_session, DEV)
    assert g["reply"] and g["face"] == "happy"


# ---------------------------------------------------------------- websocket dispatch
def test_websocket_chat_mode_dispatch(client, db_session, monkeypatch):
    class _Shared:
        def __getattr__(self, n):
            return getattr(db_session, n)

        def close(self):
            pass
    monkeypatch.setattr("app.voice.runner.SessionLocal", lambda: _Shared())
    monkeypatch.setattr(speech_service, "synthesize", lambda t: (tone(100), RATE))
    monkeypatch.setattr(speech_service, "transcribe", lambda p, r=None: "bye")
    script_llm(monkeypatch, [{"reply": "Hello you!", "face": "happy"}, {"reply": "Bye!", "end": True}])
    with client.websocket_connect(f"/ws/audio/{DEV}") as ws:
        ws.send_text(json.dumps({"type": "hello", "device_id": DEV, "sample_rate": RATE, "mode": "chat"}))
        end = None
        while end is None:
            m = ws.receive()
            if m.get("bytes"):
                continue
            d = json.loads(m["text"])
            if d["type"] == "speak_end":
                ws.send_text(json.dumps({"type": "speak_done"}))
            elif d["type"] == "listen":
                ws.send_bytes(tone(600) + silence(1600))
            elif d["type"] == "session_end":
                end = d
        assert end == {"type": "session_end", "score": None, "mode": "chat"}


# ---------------------------------------------------------------- Contract B: tasks + touch
def test_tasks_update_payload_limits(db_session):
    now = datetime.now(timezone.utc)
    for i in range(10):
        TaskService.create_task(db_session, TaskCreate(title=f"task {i} " + "x" * 60,
                                                       due_date=now + timedelta(hours=10 - i)))
    TaskService.create_task(db_session, TaskCreate(title="no due"))
    p = TaskService.device_payload(db_session)
    assert p["count"] == 8 and len(p["tasks"]) == 8
    assert all(len(t["title"]) <= 40 and t["due"] for t in p["tasks"])
    assert p["tasks"][0]["title"].startswith("task 9")          # soonest first


def test_tasks_request_handler_replies(db_session, monkeypatch):
    monkeypatch.setattr(handlers, "SessionLocal", lambda: type("S", (), {
        "__getattr__": lambda s, n: getattr(db_session, n), "close": lambda s: None})())
    TaskService.create_task(db_session, TaskCreate(title="Water plants"))
    pub = Pub()
    r = handlers.handle_incoming_tasks_request(f"dove/devices/{DEV}/tasks/request", b'{"ts":"2026-12-01T10:00:00Z"}', pub)
    assert r["status"] == "sent"
    dev, cmd, payload = pub.cmds[0]
    assert (dev, cmd) == (DEV, "tasks_update") and payload["count"] == 1 and payload["tasks"][0]["due"] is None
    # forbidden keys are rejected
    r = handlers.handle_incoming_tasks_request(f"dove/devices/{DEV}/tasks/request", b'{"image":"abc"}', pub)
    assert r["status"] == "rejected" and len(pub.cmds) == 1


def test_rest_task_changes_publish_tasks_update(client, db_session, monkeypatch):
    pub = Pub()   # the device row is seeded by init_db
    monkeypatch.setattr("app.api.v1.tasks.mqtt_service", pub)
    tid = client.post("/api/v1/tasks", json={"title": "Stretch"}).json()["id"]
    assert pub.cmds[-1][1] == "tasks_update" and pub.cmds[-1][2]["count"] == 1
    client.patch(f"/api/v1/tasks/{tid}", json={"status": "completed"})
    assert pub.cmds[-1][2]["count"] == 0
    client.post("/api/v1/tasks", json={"title": "Again"})
    t2 = client.get("/api/v1/tasks?status=pending").json()[0]["id"]
    client.delete(f"/api/v1/tasks/{t2}")
    assert pub.cmds[-1][2]["count"] == 0 and len(pub.cmds) == 4


def test_touch_handler_counts_and_guards():
    handlers.touch_stats.clear()
    t = f"dove/devices/{DEV}/touch"
    assert handlers.handle_incoming_touch(t, b'{"gesture":"tap","ts":"x"}')["count"] == 1
    assert handlers.handle_incoming_touch(t, b'{"gesture":"tap"}')["count"] == 2
    assert handlers.handle_incoming_touch(t, b'{"gesture":"long_hold"}')["status"] == "logged"
    assert handlers.handle_incoming_touch(t, b'{"gesture":"poke"}')["status"] == "ignored"
    assert handlers.handle_incoming_touch(t, b'{"gesture":"tap","image":"x"}')["status"] == "rejected"
    assert handlers.handle_incoming_touch(t, b'nope')["status"] == "error"
    assert handlers.touch_stats[DEV] == {"tap": 2, "long_hold": 1}
