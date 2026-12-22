"""Request dependencies: database session, tenant from the API key, admin check, errors."""

from __future__ import annotations

import hmac
from collections.abc import Iterator
from typing import Annotated

from fastapi import Depends, Header, Request
from sqlalchemy.orm import Session

from leadscore.config import Settings
from leadscore.db.models import Tenant
from leadscore.db.repo import tenant_by_key
from leadscore.scoring import ScoringService


class ApiError(Exception):
    """An error with a stable machine-readable code and a message for humans."""

    def __init__(self, status: int, code: str, message: str, details: list | dict | None = None):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.details = details


def get_settings_dep(request: Request) -> Settings:
    return request.app.state.settings


def get_scoring(request: Request) -> ScoringService:
    return request.app.state.scoring


def get_session(request: Request) -> Iterator[Session]:
    session = request.app.state.session_factory()
    try:
        yield session
    finally:
        session.close()


SessionDep = Annotated[Session, Depends(get_session)]


def get_tenant(
    session: SessionDep,
    x_api_key: Annotated[str | None, Header(description="The tenant's API key")] = None,
) -> Tenant:
    """The tenant always comes from the API key, never from the request body or URL."""
    if not x_api_key:
        raise ApiError(401, "missing_api_key", "Send your API key in the X-API-Key header.")
    tenant = tenant_by_key(session, x_api_key)
    if tenant is None:
        raise ApiError(401, "invalid_api_key", "The API key is not valid.")
    return tenant


def require_admin(
    request: Request,
    x_admin_key: Annotated[str | None, Header(description="The admin key")] = None,
) -> None:
    expected = request.app.state.settings.admin_api_key
    if not expected:
        raise ApiError(403, "admin_disabled", "Admin endpoints are off: ADMIN_API_KEY is not set.")
    # compare_digest takes the same time whether the first or last character differs.
    if not x_admin_key or not hmac.compare_digest(x_admin_key.encode(), expected.encode()):
        raise ApiError(
            401, "invalid_admin_key", "Send a valid admin key in the X-Admin-Key header."
        )


TenantDep = Annotated[Tenant, Depends(get_tenant)]
ScoringDep = Annotated[ScoringService, Depends(get_scoring)]
SettingsDep = Annotated[Settings, Depends(get_settings_dep)]
