from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_current_user
from app.db.session import get_db
from app.models.user import User
from app.schemas.reminder import DeviceRegisterRequest, DeviceRegisterResponse
from app.services.notification_delivery import notification_delivery_service

router = APIRouter()


@router.post("/register", response_model=DeviceRegisterResponse)
async def register_device(
    payload: DeviceRegisterRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    device = await notification_delivery_service.register_device(
        db=db, user_id=current_user.id, payload=payload
    )
    return DeviceRegisterResponse(
        id=device.id,
        device_id=device.device_id,
        platform=device.platform,
        has_push_token=bool(device.expo_push_token),
        is_active=device.is_active,
        last_seen_at=device.last_seen_at,
    )


@router.delete("/{device_id}", status_code=status.HTTP_204_NO_CONTENT)
async def unregister_device(
    device_id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    removed = await notification_delivery_service.unregister_device(
        db=db, user_id=current_user.id, device_id=device_id
    )
    if not removed:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Device registration not found",
        )
