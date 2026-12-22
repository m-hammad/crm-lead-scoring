"""Build the FastAPI app. Run with: uvicorn leadscore.api.main:create_app --factory"""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from leadscore import __doc__ as package_doc
from leadscore.api import admin, public
from leadscore.api.deps import ApiError, ScoringDep, SessionDep, SettingsDep
from leadscore.batch import BatchRunner
from leadscore.config import Settings, get_settings
from leadscore.db.session import make_session_factory
from leadscore.registry.base import GLOBAL_SCOPE, ModelStore
from leadscore.registry.factory import make_store
from leadscore.scoring import NoModelAvailable, ScoringService

log = logging.getLogger(__name__)


class Utf8JSONResponse(JSONResponse):
    """JSON is always UTF-8, but Windows PowerShell 5.1 decodes a response that doesn't name its
    charset as Latin-1, which garbles the curly quotes in the reasons. The header says so."""

    media_type = "application/json; charset=utf-8"


def _error(
    status: int, code: str, message: str, details: list | dict | None = None
) -> JSONResponse:
    body: dict = {"error": code, "message": message}
    if details is not None:
        body["details"] = details
    return Utf8JSONResponse(status_code=status, content=body)


def create_app(
    settings: Settings | None = None,
    store: ModelStore | None = None,
    session_factory: sessionmaker[Session] | None = None,
    batch_runner: BatchRunner | None = None,
) -> FastAPI:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    settings = settings or get_settings()
    if batch_runner is None:
        from leadscore.worker.queue import RQBatchRunner

        batch_runner = RQBatchRunner(settings.redis_url, settings.queue_name)

    app = FastAPI(
        title="Lead scoring API",
        version="1.0.0",
        description=(package_doc or "")
        + " Tenant endpoints need an X-API-Key header; admin endpoints need X-Admin-Key.",
        default_response_class=Utf8JSONResponse,
    )
    app.state.settings = settings
    app.state.session_factory = session_factory or make_session_factory(settings.database_url)
    app.state.scoring = ScoringService(
        store or make_store(settings), settings.model_refresh_seconds
    )
    app.state.batch_runner = batch_runner

    @app.exception_handler(ApiError)
    async def api_error(_: Request, exc: ApiError) -> JSONResponse:
        return _error(exc.status, exc.code, exc.message, exc.details)

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        details = [
            {
                "field": ".".join(str(part) for part in err["loc"] if part != "body"),
                "message": err["msg"],
            }
            for err in exc.errors()
        ]
        return _error(422, "invalid_request", "The request is not valid. See 'details'.", details)

    @app.exception_handler(NoModelAvailable)
    async def no_model(_: Request, exc: NoModelAvailable) -> JSONResponse:
        return _error(503, "model_unavailable", str(exc))

    @app.exception_handler(IntegrityError)
    async def conflict(_: Request, exc: IntegrityError) -> JSONResponse:
        log.warning("Integrity error: %s", exc.orig)
        return _error(409, "conflict", "A concurrent change conflicted with this one. Try again.")

    @app.get("/health", tags=["health"])
    def health(session: SessionDep, scoring: ScoringDep, settings: SettingsDep) -> JSONResponse:
        try:
            session.execute(text("SELECT 1"))
            database = "ok"
        except Exception:  # noqa: BLE001 - report, don't crash
            database = "unavailable"
        champion = scoring.champion(GLOBAL_SCOPE)
        healthy = database == "ok"
        return Utf8JSONResponse(
            status_code=200 if healthy else 503,
            content={
                "status": "ok" if healthy else "degraded",
                "database": database,
                "model_store": settings.model_store,
                "global_model_version": champion.version if champion else None,
            },
        )

    app.include_router(public.router)
    app.include_router(admin.router)
    return app
