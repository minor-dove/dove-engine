"""
Free-conversation ("chat mode") brain for Dove. Never creates a StressSession and never produces a score.

One LLM call per turn returns structured JSON (JSON mode works on both Groq and Gemini via
llm_service.generate_json; native tool calling differs per provider, so JSON mode is the portable choice):
  {"reply": "...", "face": "happy", "end": false,
   "action": null | {"type":"create_task","title":"..","due":"ISO|null"} | {"type":"list_tasks"}
                  | {"type":"complete_task","match":".."}}
"""

import logging
import random
import re
import time
from datetime import datetime, timezone
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from app.core.security import ensure_utc
from app.models.conversation import ConversationMessage, ConversationSession
from app.models.task import TaskItem
from app.schemas.task import TaskCreate, TaskUpdate
from app.services import llm_service
from app.services.conversation_context import daypart_for, time_label, user_tz
from app.services.memory_service import MemoryService
from app.services.profile_service import ProfileService
from app.services.task_service import TaskService

logger = logging.getLogger(__name__)

CHAT_TRIGGER = "voice_chat"       # ConversationSession.trigger_type that marks a chat transcript
MAX_TURNS = 12
FACES = ("happy", "neutral", "idle", "curious", "concerned", "sad", "excited", "startled", "surprised", "sleepy")

GOODBYE_RE = re.compile(
    r"\b(good ?bye|bye( bye)?|good ?night|see (you|ya)|talk (to you )?later|catch you later|"
    r"that'?s (all|it)|i('?m| am) (done|going)|gotta go|have to go|stop (talking|chatting)|"
    r"leave me alone|never ?mind)\b", re.I)

SYSTEM_PROMPT = """You are Dove, a small playful, caring desk-pet friend who lives on the user's desk. You have a \
little face, you love company, you are curious, a bit cheeky and genuinely kind. You are talking out loud, so:
- Reply in 1 or 2 SHORT spoken sentences (max ~35 words). No markdown, no lists, no emojis, no stage directions.
- Sound like a charming friend, not an assistant. Stay in character as a desk pet ("I've been guarding your desk", \
"my little face lit up") but never invent facts about the user's life.
- Answer small talk warmly ("how are you?" gets a real, in-character answer, then a light question back sometimes).
- If the user seems down, be gentle and brief; if they share good news, celebrate. You are not a therapist and \
never diagnose or score anything.
- Use what you know about the user naturally, sparingly, never recite it.

You also manage the user's to-do list. Open tasks are listed below. Decide whether the user wants to:
- create a task or reminder ("remind me to call mom at 6", "add buy milk", "I need to submit the report tomorrow morning")
- hear their tasks ("what are my tasks?", "what's on my list?")
- complete a task ("I called mom", "done with the report", "mark buy milk as done")
For create_task give a short title (verb first, under 40 chars, e.g. "Call mom") and "due" as a full ISO 8601 \
datetime WITH the user's UTC offset computed from the current local time below, or null when no time was given. \
"at 6" with no am/pm means the next upcoming 6 (use sense: 6 in the evening for a reminder to call someone). \
"tomorrow morning" = tomorrow 09:00, "tonight" = 20:00, "this afternoon" = 15:00, "in 2 hours" = now + 2h. \
Always confirm creations briefly in the reply ("Got it, call mom at 6. I'll remember!"). \
For list_tasks, read at most 3 open tasks naturally in the reply, soonest first, and say how many more there are; \
if there are none, say so cheerfully. For complete_task put words from the task in "match" and cheer them on.

Respond with ONE JSON object and nothing else:
{"reply": "<what you say out loud>", "face": "<one of: happy, neutral, curious, concerned, sad, excited, surprised, sleepy>", \
"end": <true only if the user is saying goodbye or wants to stop>, "action": null or one action object as above}
"""


# ------------------------------------------------------------------ helpers
def is_goodbye(text: str) -> bool:
    return bool(GOODBYE_RE.search(text or ""))


def _fmt_due(due: Optional[datetime], tz, now_local: datetime) -> str:
    if not due:
        return "no time"
    d = ensure_utc(due).astimezone(tz)
    day = ("today" if d.date() == now_local.date()
           else "tomorrow" if (d.date() - now_local.date()).days == 1 else d.strftime("%a %d %b"))
    return f"{day} {d.strftime('%H:%M')}"


def _open_tasks(db: Session) -> List[TaskItem]:
    return TaskService.list_tasks(db, status="pending", limit=20)


def _spoken_time(d: datetime) -> str:
    h = d.hour % 12 or 12
    return f"{h}" if d.minute == 0 else f"{h}:{d.minute:02d}"


def parse_due(raw: Any, tz) -> Optional[datetime]:
    """ISO string from the LLM -> aware UTC datetime. Naive values are read as the user's local time."""
    if not raw or not isinstance(raw, str) or raw.strip().lower() in ("null", "none", ""):
        return None
    try:
        d = datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if d.tzinfo is None:
        d = d.replace(tzinfo=tz)
    return d.astimezone(timezone.utc)


def match_task(tasks: List[TaskItem], phrase: str) -> Optional[TaskItem]:
    phrase = (phrase or "").lower().strip()
    if not phrase:
        return None
    pw = set(re.findall(r"[a-z0-9']+", phrase))
    best, best_score = None, 0.0
    for t in tasks:
        title = t.title.lower()
        tw = set(re.findall(r"[a-z0-9']+", title))
        overlap = len(pw & tw) / max(1, min(len(pw), len(tw)))
        score = max(overlap, SequenceMatcher(None, phrase, title).ratio())
        if score > best_score:
            best, best_score = t, score
    return best if best_score >= 0.5 else None


GREETINGS = {
    "morning": ["Good morning! I saved the best spot on your desk for you. How did you sleep?",
                "Morning, you! I've been keeping your chair warm. What's the plan today?"],
    "afternoon": ["Hey you! I was just getting a little sleepy over here. How's your afternoon going?",
                  "Oh, hi! Perfect timing, I was getting lonely. What are you up to?"],
    "evening": ["Hey, you made it to the evening! How was your day?",
                "Hi there! I'm so glad you stopped to chat. How are you feeling tonight?"],
    "night": ["Hey night owl! I'm still awake if you want company. What's on your mind?",
              "Oh hi, it's late! I'm all ears. How are you doing?"],
}
SIGNOFFS = ["Okay, I'll be right here on your desk. Talk soon!", "That was nice. I'm here whenever you want me!",
            "Alright, go be wonderful. See you soon!"]


def _json_call(system: str, prompt: str, max_tokens: int, temperature: float) -> Optional[Dict[str, Any]]:
    """generate_json with one retry: Groq JSON mode occasionally answers 400 json_validate_failed when the model
    emits plain text instead of an object; a second attempt (cooler) almost always succeeds."""
    out = llm_service.generate_json(system, prompt, max_tokens=max_tokens, temperature=temperature)
    if not isinstance(out, dict) and llm_service.provider() is not None:
        logger.info("chat: event=llm_retry")
        out = llm_service.generate_json(system, prompt, max_tokens=max_tokens, temperature=max(0.2, temperature - 0.4))
    return out if isinstance(out, dict) else None


class ChatService:
    # ---------------------------------------------------------------- prompt building
    @staticmethod
    def _context(db: Session, device_id: str, user_text: str = "") -> Dict[str, Any]:
        tz = user_tz(db)
        now_local = datetime.now(timezone.utc).astimezone(tz)
        tasks = _open_tasks(db)
        mems: List[str] = []
        if user_text:
            try:
                mems = [m.content for m in MemoryService.search_memories(db, user_text, limit=3, min_similarity=0.25)]
            except Exception:
                pass
        return {"tz": tz, "now": now_local, "tasks": tasks, "memories": mems,
                "profile": ProfileService.render_for_prompt(ProfileService.get(db, device_id))}

    @staticmethod
    def _system(ctx: Dict[str, Any]) -> str:
        now = ctx["now"]
        tasks = ctx["tasks"]
        lines = [SYSTEM_PROMPT,
                 f"Current local time for the user: {now.isoformat(timespec='minutes')} "
                 f"({now.strftime('%A')}, {time_label(now.hour)}, UTC offset {now.strftime('%z')}).",
                 "Open tasks (soonest first): " + (
                     "; ".join(f"{t.title} [{_fmt_due(t.due_date, ctx['tz'], now)}]" for t in tasks[:10])
                     if tasks else "none"),
                 "What you know about the user:\n" + ctx["profile"]]
        if ctx["memories"]:
            lines.append("Relevant memories: " + " | ".join(ctx["memories"]))
        return "\n".join(lines)

    @staticmethod
    def _transcript(history: List[Dict[str, str]]) -> str:
        return "\n".join(f"{'User' if h['role'] == 'user' else 'Dove'}: {h['content']}" for h in history[-12:])

    # ---------------------------------------------------------------- LLM turns
    @staticmethod
    def greet(db: Session, device_id: str) -> Dict[str, Any]:
        ctx = ChatService._context(db, device_id)
        t0 = time.monotonic()
        out = _json_call(
            ChatService._system(ctx),
            "The user just long-pressed you to chat and has not said anything yet. Greet them first: ONE short, "
            "warm, playful sentence or two, fitting the time of day, and invite them to talk. Vary your wording. "
            "If you know something about them, you may gently mention it. action must be null, end false.",
            200, 0.9)
        reply = ChatService._clean((out or {}).get("reply"))
        if not reply:
            reply = random.choice(GREETINGS[daypart_for(ctx["now"].hour)])
        face = (out or {}).get("face")
        logger.info("chat: device=%s event=greet llm=%s ms=%d", device_id, bool(out), (time.monotonic() - t0) * 1000)
        return {"reply": reply, "face": face if face in FACES else "happy"}

    @staticmethod
    def _clean(text: Any) -> str:
        if not isinstance(text, str):
            return ""
        text = re.sub(r"[*_`#>]+", "", text)
        text = re.sub(r"[\U0001F300-\U0001FAFF☀-➿]", "", text)
        return re.sub(r"\s+", " ", text).strip()

    @staticmethod
    def turn(db: Session, device_id: str, history: List[Dict[str, str]], user_text: str,
             turn_no: int = 1, mqtt_publisher: Optional[Any] = None) -> Dict[str, Any]:
        """One conversational turn. history already includes the latest user message. Applies any task action.
        Returns {reply, face, end, action, intent}."""
        t0 = time.monotonic()
        ctx = ChatService._context(db, device_id, user_text)
        wrap = turn_no >= MAX_TURNS
        prompt = ("Conversation so far:\n" + ChatService._transcript(history) +
                  "\n\nReply as Dove to the user's last message." +
                  (" This is the last turn: wrap up warmly and say goodbye, end=true." if wrap else ""))
        out = _json_call(ChatService._system(ctx), prompt, 400, 0.8)
        goodbye = is_goodbye(user_text)
        if not isinstance(out, dict) or not ChatService._clean(out.get("reply")):
            out = ChatService._fallback(user_text, ctx, goodbye)
            intent = "fallback"
        else:
            intent = "llm"
        reply = ChatService._clean(out.get("reply"))
        action = out.get("action") if isinstance(out.get("action"), dict) else None
        face = out.get("face") if out.get("face") in FACES else "neutral"
        end = bool(out.get("end")) or goodbye or wrap

        action_log = "none"
        if action:
            reply, action_log = ChatService._apply(db, device_id, action, reply, ctx, mqtt_publisher)
        logger.info("chat: device=%s mode=chat turn=%d intent=%s action=%s face=%s end=%s ms=%d",
                    device_id, turn_no, intent, action_log, face, end, (time.monotonic() - t0) * 1000)
        return {"reply": reply, "face": face, "end": end, "action": action_log, "intent": intent}

    @staticmethod
    def _fallback(user_text: str, ctx: Dict[str, Any], goodbye: bool) -> Dict[str, Any]:
        """LLM unavailable: stay friendly, still support goodbye and 'what are my tasks'."""
        low = user_text.lower()
        if goodbye:
            return {"reply": random.choice(SIGNOFFS), "face": "happy", "end": True}
        if "task" in low or "to do" in low or "to-do" in low or "my list" in low:
            ts = ctx["tasks"][:3]
            if not ts:
                return {"reply": "Your list is empty. Enjoy the calm!", "face": "happy", "action": None}
            return {"reply": "You have " + ChatService._join([t.title for t in ts]) + ".", "face": "neutral"}
        return {"reply": random.choice(["I'm right here with you. Tell me more!",
                                        "Mmm, I'm listening. What else is on your mind?",
                                        "I love hearing your voice. Go on!"]), "face": "curious"}

    @staticmethod
    def _join(items: List[str]) -> str:
        return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]

    # ---------------------------------------------------------------- task actions
    @staticmethod
    def _apply(db: Session, device_id: str, action: Dict[str, Any], reply: str, ctx: Dict[str, Any],
               publisher: Optional[Any]):
        kind = str(action.get("type") or "").lower()
        tz = ctx["tz"]
        try:
            if kind == "create_task":
                title = ChatService._clean(action.get("title"))[:120]
                if not title:
                    return reply, "create_task:invalid"
                due = parse_due(action.get("due"), tz)
                dup = next((t for t in ctx["tasks"] if t.title.lower() == title.lower()), None)
                if dup:
                    return reply, f"create_task:duplicate id={dup.id}"
                task = TaskService.create_task(db, TaskCreate(title=title, due_date=due))
                TaskService.notify_devices(db, publisher)
                return reply, f"create_task id={task.id} title={title!r} due={due.isoformat() if due else None}"
            if kind == "list_tasks":
                return reply, f"list_tasks n={len(ctx['tasks'])}"
            if kind == "complete_task":
                task = match_task(ctx["tasks"], str(action.get("match") or ""))
                if not task:
                    return ("Hmm, I couldn't find a task like that on your list."), "complete_task:no_match"
                TaskService.update_task(db, task.id, TaskUpdate(status="completed"))
                TaskService.notify_devices(db, publisher)
                return reply, f"complete_task id={task.id} title={task.title!r}"
        except Exception as e:
            logger.error("chat: task action %s failed: %s: %s", kind, type(e).__name__, e)
            return "Oops, I couldn't save that one. Could you tell me again?", f"{kind}:error"
        return reply, f"{kind or 'unknown'}:ignored"

    # ---------------------------------------------------------------- persistence
    @staticmethod
    def open_session(db: Session, device_id: str) -> str:
        s = ConversationSession(device_id=device_id, is_active=True, trigger_type=CHAT_TRIGGER,
                                started_at=datetime.now(timezone.utc))
        db.add(s)
        db.commit()
        return s.id

    @staticmethod
    def add_message(db: Session, session_id: str, role: str, text: str, mood: Optional[str] = None) -> None:
        db.add(ConversationMessage(session_id=session_id, role=role, content=text, mood_context=mood))
        db.commit()

    @staticmethod
    def close_session(db: Session, session_id: str) -> None:
        s = db.get(ConversationSession, session_id)
        if s and s.is_active:
            s.is_active = False
            s.ended_at = datetime.now(timezone.utc)
            db.commit()
