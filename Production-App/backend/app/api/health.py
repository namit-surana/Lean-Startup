"""Liveness and readiness endpoints for operators and load balancers."""

from typing import Literal

from fastapi import APIRouter, Request
from pydantic import BaseModel

from app.core.config import Settings

router = APIRouter(prefix="/health", tags=["health"])


class LivenessResponse(BaseModel):
    status: Literal["alive"]
    service: str
    version: str
    environment: str


class ReadinessResponse(BaseModel):
    status: Literal["ready"]
    checks: dict[str, Literal["ok"]]


@router.get("/live", response_model=LivenessResponse)
async def live(request: Request) -> LivenessResponse:
    """The API process is running and can serve HTTP."""
    settings: Settings = request.app.state.settings
    return LivenessResponse(
        status="alive",
        service=settings.app_name,
        version=settings.version,
        environment=settings.environment,
    )


@router.get("/ready", response_model=ReadinessResponse)
async def ready() -> ReadinessResponse:
    """Required Phase 1 dependencies are ready.

    Database and Redis checks will be added when those dependencies exist.
    """
    return ReadinessResponse(status="ready", checks={"api": "ok"})
