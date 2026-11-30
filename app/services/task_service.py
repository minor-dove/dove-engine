"""
Task Service: CRUD operations and state transitions for user tasks.
"""

import logging
from typing import Any, Dict, List, Optional
from datetime import datetime, timezone
from sqlalchemy.orm import Session
from sqlalchemy import desc

from app.models.task import TaskItem
from app.schemas.task import TaskCreate, TaskUpdate

logger = logging.getLogger(__name__)

DEVICE_MAX_TASKS = 8
DEVICE_TITLE_MAX = 40


class TaskService:
    @staticmethod
    def create_task(db: Session, task_in: TaskCreate) -> TaskItem:
        task = TaskItem(
            title=task_in.title.strip(),
            description=task_in.description.strip() if task_in.description else None,
            due_date=task_in.due_date,
            status="pending",
            created_at=datetime.now(timezone.utc),
            updated_at=datetime.now(timezone.utc)
        )
        db.add(task)
        db.commit()
        db.refresh(task)
        return task

    @staticmethod
    def get_task(db: Session, task_id: int) -> Optional[TaskItem]:
        return db.query(TaskItem).filter(TaskItem.id == task_id).first()

    @staticmethod
    def list_tasks(
        db: Session,
        status: Optional[str] = None,
        limit: int = 50,
        skip: int = 0
    ) -> List[TaskItem]:
        query = db.query(TaskItem)
        if status:
            query = query.filter(TaskItem.status == status)
        return query.order_by(TaskItem.due_date.asc().nulls_last(), desc(TaskItem.created_at)).offset(skip).limit(limit).all()

    @staticmethod
    def update_task(db: Session, task_id: int, task_in: TaskUpdate) -> Optional[TaskItem]:
        task = TaskService.get_task(db, task_id)
        if not task:
            return None

        if task_in.title is not None:
            task.title = task_in.title.strip()
        if task_in.description is not None:
            task.description = task_in.description.strip() if task_in.description else None
        if task_in.status is not None:
            task.status = task_in.status.lower()
        if task_in.due_date is not None:
            task.due_date = task_in.due_date

        task.updated_at = datetime.now(timezone.utc)
        db.commit()
        db.refresh(task)
        return task

    @staticmethod
    def delete_task(db: Session, task_id: int) -> bool:
        task = TaskService.get_task(db, task_id)
        if not task:
            return False
        db.delete(task)
        db.commit()
        return True

    # ---------- device sync (Contract B: MQTT `tasks_update`) ----------
    @staticmethod
    def device_payload(db: Session) -> Dict[str, Any]:
        """{"tasks":[{"id","title"<=40,"due":"HH:MM"|null}], "count":N}: max 8 open tasks, soonest due first."""
        from app.core.security import ensure_utc
        from app.services.conversation_context import user_tz
        tz = user_tz(db)
        open_tasks = TaskService.list_tasks(db, status="pending", limit=DEVICE_MAX_TASKS)
        out = []
        for t in open_tasks:
            title = (t.title or "").strip()
            if len(title) > DEVICE_TITLE_MAX:
                title = title[:DEVICE_TITLE_MAX].rstrip()   # OLED font is ASCII: no ellipsis glyph
            due = ensure_utc(t.due_date).astimezone(tz).strftime("%H:%M") if t.due_date else None
            out.append({"id": str(t.id), "title": title, "due": due})
        return {"tasks": out, "count": len(out)}

    @staticmethod
    def notify_devices(db: Session, publisher: Optional[Any], device_id: Optional[str] = None) -> int:
        """Publish `tasks_update` to one device, or to every known device when device_id is None.
        Never raises: a failed publish must not break the REST/voice call that changed a task."""
        if publisher is None:
            return 0
        try:
            from app.models.device import Device
            payload = TaskService.device_payload(db)
            ids = [device_id] if device_id else [d.id for d in db.query(Device).all()]
            sent = 0
            for did in ids:
                if publisher.publish_command(did, "tasks_update", payload):
                    sent += 1
            logger.info("tasks: event=tasks_update device=%s count=%d delivered=%d/%d",
                        device_id or "*", payload["count"], sent, len(ids))
            return sent
        except Exception as e:
            logger.error("tasks: tasks_update publish failed: %s: %s", type(e).__name__, e)
            return 0
