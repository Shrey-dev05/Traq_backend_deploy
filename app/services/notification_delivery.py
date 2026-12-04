from __future__ import annotations

from datetime import datetime, timezone
import os
from typing import Any, Dict, List, Optional, Protocol

import httpx
from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.logging import logger
from app.models.reminder import DeviceInstallation, Reminder, ReminderDelivery
from app.schemas.reminder import (
    DeviceRegisterRequest,
    ReminderDeliverySyncEntry,
)

EXPO_PUSH_URL = "https://exp.host/--/api/v2/push/send"


class NotificationDeliveryAdapter(Protocol):
    async def send_push_notifications(
        self,
        messages: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        ...


class ExpoPushDeliveryAdapter:
    """
    Pluggable remote push delivery adapter for Expo Push Service.
    Disabled by default in local dev unless ENABLE_REMOTE_EXPO_PUSH=true so tests
    and offline dev environments never make unexpected external HTTP calls.
    """

    def __init__(self, enabled: Optional[bool] = None):
        if enabled is None:
            self.enabled = bool(settings.ENABLE_REMOTE_EXPO_PUSH)
        else:
            self.enabled = enabled

    async def send_push_notifications(
        self,
        messages: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        if not self.enabled or not messages:
            return []
        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                resp = await client.post(
                    EXPO_PUSH_URL,
                    json=messages,
                    headers={"Accept": "application/json", "Content-Type": "application/json"},
                )
                if resp.status_code >= 400:
                    logger.warning("Expo Push returned status %s", resp.status_code)
                    return []
                payload = resp.json()
                data = payload.get("data")
                return data if isinstance(data, list) else []
        except Exception as exc:
            logger.warning("Expo Push delivery attempt failed: %s", exc)
            return []


class NotificationDeliveryService:
    def __init__(self, adapter: Optional[NotificationDeliveryAdapter] = None):
        self._adapter = adapter or ExpoPushDeliveryAdapter()

    async def register_device(
        self,
        db: AsyncSession,
        user_id: str,
        payload: DeviceRegisterRequest,
    ) -> DeviceInstallation:
        now = datetime.now(timezone.utc)
        existing_res = await db.execute(
            select(DeviceInstallation)
            .where(
                DeviceInstallation.user_id == user_id,
                DeviceInstallation.device_id == payload.device_id,
            )
            .limit(1)
        )
        device = existing_res.scalar_one_or_none()
        if device:
            device.platform = payload.platform
            if payload.expo_push_token is not None:
                device.expo_push_token = payload.expo_push_token
            device.is_active = True
            device.last_seen_at = now
        else:
            device = DeviceInstallation(
                user_id=user_id,
                device_id=payload.device_id,
                platform=payload.platform,
                expo_push_token=payload.expo_push_token,
                is_active=True,
                last_seen_at=now,
            )
            db.add(device)
        await db.commit()
        await db.refresh(device)
        return device

    async def unregister_device(
        self,
        db: AsyncSession,
        user_id: str,
        device_id: str,
    ) -> bool:
        res = await db.execute(
            select(DeviceInstallation)
            .where(
                DeviceInstallation.user_id == user_id,
                DeviceInstallation.device_id == device_id,
            )
            .limit(1)
        )
        device = res.scalar_one_or_none()
        if not device:
            return False
        device.is_active = False
        device.expo_push_token = None
        await db.execute(
            delete(ReminderDelivery).where(
                ReminderDelivery.user_id == user_id,
                ReminderDelivery.device_id == device_id,
            )
        )
        await db.commit()
        return True

    async def sync_device_deliveries(
        self,
        db: AsyncSession,
        user_id: str,
        reminder: Reminder,
        device_id: str,
        entries: List[ReminderDeliverySyncEntry],
    ) -> List[ReminderDelivery]:
        incoming_keys = {e.occurrence_key for e in entries}
        existing_res = await db.execute(
            select(ReminderDelivery).where(
                ReminderDelivery.user_id == user_id,
                ReminderDelivery.reminder_id == reminder.id,
                ReminderDelivery.device_id == device_id,
            )
        )
        existing_by_key = {row.occurrence_key: row for row in existing_res.scalars().all()}

        # Mark stale occurrence rows cancelled/deleted if removed from rolling window
        for key, row in list(existing_by_key.items()):
            if key not in incoming_keys:
                await db.delete(row)

        saved: List[ReminderDelivery] = []
        for entry in entries:
            sched_dt = entry.scheduled_for
            if sched_dt is not None:
                sched_dt = (
                    sched_dt.replace(tzinfo=timezone.utc)
                    if sched_dt.tzinfo is None
                    else sched_dt.astimezone(timezone.utc)
                )
            row = existing_by_key.get(entry.occurrence_key)
            if row:
                row.local_notification_id = entry.local_notification_id
                row.scheduled_for = sched_dt
                row.delivery_status = entry.delivery_status
            else:
                row = ReminderDelivery(
                    user_id=user_id,
                    reminder_id=reminder.id,
                    device_id=device_id,
                    occurrence_key=entry.occurrence_key,
                    local_notification_id=entry.local_notification_id,
                    scheduled_for=sched_dt,
                    delivery_status=entry.delivery_status,
                )
                db.add(row)
            saved.append(row)

        await db.commit()
        return saved

    async def notify_remote_devices_sync(
        self,
        db: AsyncSession,
        user_id: str,
        reminder: Reminder,
        event_kind: str,
        exclude_device_id: Optional[str] = None,
    ) -> None:
        """Send silent/metadata sync push to user's other registered active devices."""
        dev_res = await db.execute(
            select(DeviceInstallation).where(
                DeviceInstallation.user_id == user_id,
                DeviceInstallation.is_active.is_(True),
                DeviceInstallation.expo_push_token.is_not(None),
            )
        )
        devices = [
            d for d in dev_res.scalars().all()
            if d.expo_push_token and d.device_id != exclude_device_id
        ]
        if not devices:
            return

        messages = [
            {
                "to": d.expo_push_token,
                "title": "TraQ Reminder Updated" if event_kind != "due" else reminder.title,
                "body": reminder.title if event_kind == "due" else f"{reminder.title} ({event_kind})",
                "data": {
                    "kind": "quick_reminder_sync",
                    "event": event_kind,
                    "reminder_id": reminder.id,
                },
                "sound": "default" if event_kind == "due" else None,
            }
            for d in devices
        ]
        tickets = await self._adapter.send_push_notifications(messages)
        for idx, ticket in enumerate(tickets):
            if (
                isinstance(ticket, dict)
                and ticket.get("status") == "error"
                and isinstance(ticket.get("details"), dict)
                and ticket["details"].get("error") == "DeviceNotRegistered"
                and idx < len(devices)
            ):
                await db.execute(
                    update(DeviceInstallation)
                    .where(DeviceInstallation.id == devices[idx].id)
                    .values(is_active=False, expo_push_token=None)
                )
        await db.commit()


notification_delivery_service = NotificationDeliveryService()
