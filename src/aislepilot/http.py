"""Request tracing and error responses."""

import logging
import time
from uuid import uuid4

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from starlette.exceptions import HTTPException

from aislepilot.schemas.common import ErrorDetail, ErrorResponse, ValidationIssue


def configure_logging(level: str) -> logging.Logger:
    logger = logging.getLogger("aislepilot")
    logger.setLevel(level)
    logger.propagate = False
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
        logger.addHandler(handler)
    return logger


def install_http_handlers(app: FastAPI, logger: logging.Logger) -> None:
    def error_response(request: Request, status: int, detail: ErrorDetail, headers=None):
        payload = ErrorResponse(error=detail, request_id=request.state.request_id)
        return JSONResponse(
            status_code=status, content=payload.model_dump(mode="json"), headers=headers
        )

    @app.middleware("http")
    async def trace_request(request: Request, call_next) -> Response:
        request.state.request_id = uuid4().hex
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception as exc:
            logger.error(
                "request_id=%s exception_type=%s", request.state.request_id, type(exc).__name__
            )
            response = error_response(
                request,
                500,
                ErrorDetail(
                    code="internal_error",
                    message="Internal server error",
                ),
            )
        response.headers["X-Request-ID"] = request.state.request_id
        logger.info(
            "request_id=%s method=%s path=%s status=%s duration_ms=%.2f",
            request.state.request_id,
            request.method,
            request.url.path,
            response.status_code,
            (time.perf_counter() - started) * 1000,
        )
        return response

    @app.exception_handler(TimeoutError)
    @app.exception_handler(httpx.TimeoutException)
    async def timeout(request: Request, exc: Exception) -> JSONResponse:
        from aislepilot.events import emit

        emit("timeout")
        return error_response(
            request, 504, ErrorDetail(code="chat_timeout", message="请求超时，请重试。")
        )

    @app.exception_handler(httpx.HTTPError)
    @app.exception_handler(ValidationError)
    async def upstream_error(request: Request, exc: Exception) -> JSONResponse:
        status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
        logger.warning(
            "request_id=%s upstream_error=%s status=%s",
            request.state.request_id,
            type(exc).__name__,
            status,
        )
        if isinstance(exc, httpx.NetworkError) or status in (404, 429, 503):
            return error_response(
                request, 503, ErrorDetail(code="unavailable", message="暂时无法回复，请稍后重试。")
            )
        return error_response(
            request, 502, ErrorDetail(code="upstream_error", message="获取回复失败，请重试。")
        )

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError) -> JSONResponse:
        issues = [
            ValidationIssue(loc=list(item["loc"]), msg=item["msg"], type=item["type"])
            for item in exc.errors()
        ]
        return error_response(
            request,
            422,
            ErrorDetail(
                code="validation_error",
                message="Request does not match the API contract",
                issues=issues,
            ),
        )

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException) -> JSONResponse:
        return error_response(
            request,
            exc.status_code,
            ErrorDetail(code="http_error", message=str(exc.detail)),
            exc.headers,
        )
