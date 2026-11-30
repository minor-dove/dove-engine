"""Natural check-in: consent opener, one-LLM-call turns, rotation, personalisation, test sessions."""

import time
from datetime import datetime, timezone

import pytest

from app.models.stress import StressSession
from app.services import stress_service
from app.services.device_state_service import DeviceStateService
from app.services.memory_service import MemoryService
from app.services.profile_service import ProfileService
from app.services.stress_items import plan_items
from app.services.stress_planner import StressPlanner
from app.services.stress_service import StressService, classify_consent_heuristic, clean_spoken

DEV = "dove-esp32-01"


def _at(h, m=0, day=23):
    return datetime(2026, 11, day, h, m, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def utc_user(db_session):
    from app.models.preference import UserPreference
    db_session.query(UserPreference).filter(UserPreference.id == 1).first().timezone = "UTC"
    db_session.commit()


class Fake:
    def __init__(self, value=2, consent="yes", reply="That sounds like a lot. What's been on your mind most?"):
        self.value, self.consent, self.reply, self.calls = value, consent, reply, []

    def __call__(self, system, user, max_tokens=200, temperature=0.0):
        if system.startswith("Dove, a desk pet"):
            self.calls.append(("consent", user))
            return {"answer": self.consent}
        if system.startswith("You are Dove"):
            self.calls.append(("turn", user))
            return {"value": self.value, "confidence": 0.9, "evidence": "q", "reply": self.reply,
                    "clarify": "Is that a big thing or a small one?"}
        self.calls.append(("profile", user))
        return None


@pytest.fixture
def llm(monkeypatch):
    f = Fake()
    monkeypatch.setattr(stress_service.llm_service, "generate_json", f)
    from app.services import profile_service
    monkeypatch.setattr(profile_service.llm_service, "generate_json", f)
    return f


@pytest.fixture
def offline(monkeypatch):
    monkeypatch.setattr(stress_service.llm_service, "generate_json", lambda *a, **k: None)


def _chat(db, now, answers, mock=None, test=False):
    r = StressService.start_session(db, DEV, mqtt_publisher=mock, now=now, is_test=test)
    sid = r["session_id"]
    for a in answers:
        r = StressService.submit_answer(db, sid, a, mqtt_publisher=mock)
    return sid, r


# ---- consent ----------------------------------------------------------------------------------------
@pytest.mark.parametrize("text,want", [
    ("yeah sure", "yes"), ("Yes please", "yes"), ("go ahead", "yes"), ("hey Dove", "yes"), ("okay", "yes"),
    ("no worries, I'm free", "yes"), ("not busy at all", "yes"),
    ("no", "no"), ("nope", "no"), ("nah not really", "no"), ("I don't want to talk", "no"),
    ("not now", "later"), ("later please", "later"), ("I'm busy right now", "later"),
    ("maybe in a bit", "later"), ("yeah but I'm in a meeting", "later"),
    ("the weather is nice", None), ("hmm", None), ("yeah no", None),
])
def test_consent_heuristic(text, want):
    assert classify_consent_heuristic(text) == want


def test_opener_asks_for_consent_and_asks_nothing_else(db_session, mock_mqtt, offline):
    r = StressService.start_session(db_session, DEV, mqtt_publisher=mock_mqtt, now=_at(9))
    assert r["consent"] == "pending" and r["question"].endswith("?") and r["progress"]["answered"] == 0
    assert "how often" not in r["question"].lower()
    start = mock_mqtt.published_commands[0]
    assert start["command_type"] == "session_start" and start["payload"]["test"] is False


def test_consent_yes_flows_into_first_topic_without_scoring(db_session, mock_mqtt, llm):
    r = StressService.start_session(db_session, DEV, mqtt_publisher=mock_mqtt, now=_at(9))
    r2 = StressService.submit_answer(db_session, r["session_id"], "yeah sure", mqtt_publisher=mock_mqtt)
    assert r2["status"] == "active" and r2["consent"] == "yes" and r2["progress"]["answered"] == 0
    assert r2["question"] == llm.reply
    assert [c[0] for c in llm.calls] == ["turn", "turn"]   # opener + first topic; consent was heuristic: no call


def test_consent_no_ends_declined_kindly_and_is_not_counted(db_session, mock_mqtt, llm):
    sid, r = _chat(db_session, _at(9), ["not now"], mock_mqtt)
    assert r["status"] == "declined" and r["score"] is None and r["items"] == []
    assert r["question"] in stress_service._GOODBYES_DECLINED
    assert mock_mqtt.published_commands[-1] == {"device_id": DEV, "command_type": "session_end",
                                                "payload": {"session_id": sid, "score": None}}
    rep = StressService.day_report(db_session, DEV, _at(9).date())
    assert rep["status"] == "no_data" and rep["completed_sessions"] == 0
    assert ProfileService.sessions_count(db_session, DEV) == 0          # nothing learned from a decline
    assert StressService.start_session(db_session, DEV, now=_at(10))["resumed"] is False   # not stuck active


def test_ambiguous_consent_asks_the_llm(db_session, llm):
    llm.consent = "later"
    r = StressService.start_session(db_session, DEV, now=_at(9))
    r = StressService.submit_answer(db_session, r["session_id"], "hmm the weather is nice")
    assert r["status"] == "declined" and ("consent", '<user_said>hmm the weather is nice</user_said>') in llm.calls


def test_ambiguous_consent_offline_carries_on(db_session, offline):
    r = StressService.start_session(db_session, DEV, now=_at(9))
    r = StressService.submit_answer(db_session, r["session_id"], "the weather is nice")
    assert r["status"] == "active" and r["consent"] == "yes"


def test_decline_waits_for_retry_then_planner_tries_again(db_session, mock_mqtt, offline):
    DeviceStateService.set_presence(db_session, DEV, True, now=_at(9, 0))
    assert StressPlanner.run(db_session, now=_at(10, 0), mqtt_publisher=mock_mqtt) == [DEV]
    s = db_session.query(StressSession).one()
    StressService.submit_answer(db_session, s.id, "no thanks", mqtt_publisher=mock_mqtt)
    assert db_session.get(StressSession, s.id).status == "declined"
    assert StressPlanner.run(db_session, now=_at(10, 5), mqtt_publisher=mock_mqtt) == []   # retry_wait
    assert StressPlanner.run(db_session, now=_at(10, 20), mqtt_publisher=mock_mqtt) == [DEV]


# ---- turns ------------------------------------------------------------------------------------------
def test_one_llm_call_per_turn_returns_score_and_next_line(db_session, mock_mqtt, llm):
    r = StressService.start_session(db_session, DEV, mqtt_publisher=mock_mqtt, now=_at(9))
    sid = r["session_id"]
    StressService.submit_answer(db_session, sid, "yes", mqtt_publisher=mock_mqtt)
    before = len(llm.calls)
    r = StressService.submit_answer(db_session, sid, "pretty stressful, the deadline is Friday",
                                    mqtt_publisher=mock_mqtt)
    assert len(llm.calls) - before == 1                       # ONE call: score + next line
    assert r["progress"]["answered"] == 1 and r["items"][0]["value"] == 2 and r["question"] == llm.reply


def test_closing_is_spoken_without_a_score(db_session, mock_mqtt, llm, monkeypatch):
    llm.reply = "Sounds like a busy one. Grab some water, you've earned it. I'll let you get back to it, talk later!"
    _, r = _chat(db_session, _at(9), ["yes", "a lot", "sometimes", "not at all"], mock_mqtt)
    assert r["status"] == "completed" and r["question"] == llm.reply
    speaks = [c["payload"]["text"] for c in mock_mqtt.published_commands if c["command_type"] == "speak"]
    assert speaks[-1] == llm.reply


def test_score_leak_and_robot_wording_and_emoji_are_rejected(db_session, mock_mqtt, llm):
    llm.reply = "Your stress score is 62 out of 100."
    _, r = _chat(db_session, _at(9), ["yes", "a lot"], mock_mqtt)
    assert "62" not in r["question"] and "score" not in r["question"].lower()
    assert clean_spoken("Great *job* 😀 `ok`") == "Great job ok"
    llm.reply = "Thanks for sharing. On a scale of one to five, how often did you feel tense?"
    _, r = _chat(db_session, _at(10), ["yes", "a lot"], mock_mqtt)
    assert "scale" not in r["question"].lower()


def test_slow_llm_falls_back_to_pre_written_line_and_keyword_score(db_session, mock_mqtt, monkeypatch):
    monkeypatch.setattr(stress_service.settings, "STRESS_TURN_TIMEOUT_S", 0.05)
    monkeypatch.setattr(stress_service.llm_service, "generate_json", lambda *a, **k: time.sleep(0.5))
    r = StressService.start_session(db_session, DEV, mqtt_publisher=mock_mqtt, now=_at(9))
    sid = r["session_id"]
    t = time.monotonic()
    r = StressService.submit_answer(db_session, sid, "sure", mqtt_publisher=mock_mqtt)
    r = StressService.submit_answer(db_session, sid, "very often", mqtt_publisher=mock_mqtt)
    assert time.monotonic() - t < 0.4
    assert r["items"][0]["value"] == 4 and r["question"].endswith("?")
    assert "how often" not in r["question"].lower() and "scale" not in r["question"].lower()


def test_followup_after_vague_answer_is_natural(db_session, mock_mqtt, llm):
    llm.value = None
    r = StressService.start_session(db_session, DEV, now=_at(9))
    StressService.submit_answer(db_session, r["session_id"], "yes")
    r = StressService.submit_answer(db_session, r["session_id"], "hmm, hard to say")
    assert r["progress"]["answered"] == 0 and r["question"] == "Is that a big thing or a small one?"


# ---- evolving sessions ------------------------------------------------------------------------------
def test_all_ten_items_are_covered_and_consecutive_sessions_differ(db_session, offline):
    plans = []
    for i in range(4):
        sid, r = _chat(db_session, _at(9, day=1 + i), ["yes", "sometimes", "sometimes", "sometimes"])
        plans.append(StressService._plan(db_session.get(StressSession, sid)))
    assert all(set(a) != set(b) for a, b in zip(plans, plans[1:]))
    assert set().union(*plans) == set(range(1, 11))


def test_plan_items_avoids_previous_session():
    first = plan_items({})
    second = plan_items({i: 1 for i in first}, recent_items={i: 1 for i in first})
    assert not set(first) & set(second)


def test_openers_and_closers_are_not_reused_back_to_back(db_session, offline):
    openers, closers = [], []
    for i in range(5):
        r = StressService.start_session(db_session, DEV, now=_at(9, day=1 + i))
        openers.append(r["question"])
        sid = r["session_id"]
        for a in ["yes", "sometimes", "sometimes", "sometimes"]:
            r = StressService.submit_answer(db_session, sid, a)
        closers.append(r["question"])
    assert all(a != b for a, b in zip(openers, openers[1:]))
    assert all(a != b for a, b in zip(closers, closers[1:]))


def test_llm_exact_repeat_of_last_opener_is_rejected(db_session, llm):
    llm.reply = "Hey, it's me! Got a minute?"
    a = StressService.start_session(db_session, DEV, now=_at(9, day=1))["question"]
    StressService.abort_session(db_session, StressService.start_session(db_session, DEV)["session_id"])
    b = StressService.start_session(db_session, DEV, now=_at(9, day=2))["question"]
    assert a == llm.reply and b != llm.reply


def test_memories_and_profile_reach_the_prompt(db_session, mock_mqtt, llm):
    MemoryService.add_memory(db_session, "has a chemistry exam on Friday")
    prof = ProfileService.get(db_session, DEV)
    prof["name"] = "Asha"
    prof["recent_sessions"] = [{"date": "2026-11-22", "daypart": "evening", "summary": "Worried about exam"}]
    ProfileService.save(db_session, DEV, prof)
    StressService.start_session(db_session, DEV, mqtt_publisher=mock_mqtt, now=_at(9))
    p = llm.calls[-1][1]
    assert "chemistry exam on Friday" in p and "Asha" in p and "Worried about exam" in p


def test_learning_stores_new_facts_as_rag_memories(db_session, mock_mqtt, monkeypatch):
    def fake(system, user, max_tokens=200, temperature=0.0):
        if system.startswith("Dove, a desk pet"):
            return {"answer": "yes"}
        if system.startswith("You are Dove"):
            return {"value": 1, "reply": "Good to hear. Talk later!", "clarify": ""}
        return {"name": "Asha", "facts": ["has a chemistry exam on Friday"], "stressors": [],
                "open_threads": [{"topic": "chemistry exam", "hint": "ask how it went"}], "summary": "Exam chat."}
    monkeypatch.setattr(stress_service.llm_service, "generate_json", fake)
    from app.services import profile_service
    monkeypatch.setattr(profile_service.llm_service, "generate_json", fake)
    _chat(db_session, _at(9), ["yes", "a little", "a little", "a little"], mock_mqtt)
    assert ProfileService.get(db_session, DEV)["name"] == "Asha"
    found = [m.content for m in MemoryService.search_memories(db_session, "chemistry exam", limit=5)]
    assert any("chemistry exam" in f for f in found)


# ---- test sessions (Contract D) ---------------------------------------------------------------------
def test_test_session_endpoint(client, db_session, mock_mqtt, monkeypatch, llm):
    from app.api.v1 import stress as api
    monkeypatch.setattr(api, "_publisher", lambda: mock_mqtt)
    r = client.post("/api/v1/stress/sessions/test", json={"device_id": DEV})
    assert r.status_code == 201 and r.json()["is_test"] is True and r.json()["consent"] == "pending"
    sid = r.json()["session_id"]
    assert mock_mqtt.published_commands[0]["payload"] == {"session_id": sid, "max_s": 600, "test": True}
    for a in ["yes", "a lot", "a lot", "a lot"]:
        res = client.post(f"/api/v1/stress/sessions/{sid}/answer", json={"text": a}).json()
    assert res["status"] == "completed" and res["is_test"] is True and res["score"] is not None
    # excluded everywhere that matters, but visible in history with the flag
    day = StressService.day_report(db_session, DEV, StressService.local_today(db_session))
    assert day["status"] == "no_data"
    hist = client.get("/api/v1/stress/days?days=2").json()
    assert hist["average_score"] is None and all(d["status"] == "no_data" for d in hist["days"])
    listed = client.get("/api/v1/stress/sessions").json()["sessions"]
    assert listed[0]["is_test"] is True and listed[0]["score"] is not None
    assert ProfileService.sessions_count(db_session, DEV) == 0      # no learning from test sessions
    assert db_session.query(stress_service.StressSession).filter_by(is_test=False).count() == 0


def test_test_session_409_in_privacy_and_404_unknown(client, db_session):
    assert client.post("/api/v1/stress/sessions/test", json={"device_id": "ghost"}).status_code == 404
    DeviceStateService.set_privacy(db_session, DEV, True)
    assert client.post("/api/v1/stress/sessions/test", json={"device_id": DEV}).status_code == 409


def test_test_sessions_do_not_affect_planner(db_session, mock_mqtt, offline):
    DeviceStateService.set_presence(db_session, DEV, True, now=_at(8, 0))
    sid, _ = _chat(db_session, _at(9, 30), ["yes", "a lot", "a lot", "a lot"], mock_mqtt, test=True)
    s = db_session.get(StressSession, sid)
    s.ended_at = _at(9, 40)
    db_session.commit()
    assert s.status == "completed" and s.is_test
    # a real session still starts at once: the test one is not counted toward gap / target / retry
    assert StressPlanner.run(db_session, now=_at(9, 45), mqtt_publisher=mock_mqtt) == [DEV]


def test_old_database_gets_is_test_and_consent_columns(monkeypatch):
    from sqlalchemy import create_engine, inspect, text
    from app.core import init_db as init_mod
    eng = create_engine("sqlite:///:memory:")
    with eng.begin() as c:
        c.execute(text("CREATE TABLE stress_sessions (id VARCHAR(36) PRIMARY KEY, status VARCHAR(16))"))
        c.execute(text("INSERT INTO stress_sessions VALUES ('a', 'completed')"))
    monkeypatch.setattr(init_mod, "engine", eng)
    init_mod._ensure_columns()
    assert {"is_test", "consent"} <= {c["name"] for c in inspect(eng).get_columns("stress_sessions")}
    with eng.connect() as c:
        assert c.execute(text("SELECT is_test, consent FROM stress_sessions")).one() == (0, "yes")
