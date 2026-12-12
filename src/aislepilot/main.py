"""Application shell; constructing it never loads data or calls external services."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from aislepilot import __version__
from aislepilot.api.routes import router
from aislepilot.config import Settings
from aislepilot.http import configure_logging, install_http_handlers
from aislepilot.schemas.common import ErrorResponse, HealthResponse
from aislepilot.services.chat import ChatService


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings if settings is not None else Settings()
    app = FastAPI(
        title="AislePilot",
        version=__version__,
        description="Service skeleton. Business endpoints return 501 until learning tasks are implemented.",
        docs_url="/docs" if settings.docs_enabled else None,
        redoc_url=None,
        openapi_url="/openapi.json" if settings.docs_enabled else None,
    )
    app.state.settings = settings
    app.state.service = ChatService(settings)
    install_http_handlers(app, configure_logging(settings.log_level))
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
        expose_headers=["X-Request-ID"],
    )

    @app.get("/healthz", response_model=HealthResponse, tags=["health"])
    def health() -> HealthResponse:
        # Process liveness only; does not mean an index/model/business flow is ready.
        return HealthResponse(service="AislePilot", version=__version__)

    app.include_router(
        router,
        prefix="/v1",
        responses={
            422: {"model": ErrorResponse, "description": "Invalid API request"},
            501: {"model": ErrorResponse, "description": "Learning implementation is pending"},
        },
    )
    return app


app = create_app()
