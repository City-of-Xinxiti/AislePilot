"""Shopping chat and SSE endpoints."""

import asyncio
import json
import logging
import sqlite3
import time
from typing import Annotated
from uuid import UUID

import httpx
from fastapi import APIRouter, Depends, Header, Request
from fastapi.responses import StreamingResponse
from pydantic import ValidationError

from aislepilot.events import sink, streaming
from aislepilot.schemas.chat import ChatRequest, ChatResponse
from aislepilot.services.chat import ChatService

router = APIRouter(tags=["chat"])


def get_chat_service(request: Request) -> ChatService:
    return request.app.state.service


Service = Annotated[ChatService, Depends(get_chat_service)]
Visitor = Annotated[UUID | None, Header(alias="X-Aisle-Visitor")]


def event(name, data):
    return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def stream_events(service, payload, visitor, trace):
    started = time.perf_counter()
    queue = asyncio.Queue()
    first = {}

    def mark(name):
        if name not in first:
            first[name] = round((time.perf_counter() - started) * 1000)

    def emit(name, data):
        if name in ("delta", "status"):
            mark(name)
            queue.put_nowait(event(name, data))

    async def produce():
        token = sink.set(emit)
        stream_token = streaming.set(True)
        try:
            response = await service.reply(payload, visitor)
            response.trace_id = trace
            if "delta" not in first:
                emit("delta", {"text": response.reply})
            queue.put_nowait(
                event("products", {"items": response.model_dump(mode="json")["products"]})
            )
            queue.put_nowait(
                event(
                    "done",
                    {
                        "reply": response.reply,
                        "session_id": response.session_id,
                        "trace_id": trace,
                        "warnings": response.warnings,
                    },
                )
            )
        except (TimeoutError, httpx.TimeoutException):
            queue.put_nowait(event("error", {"message": "请求超时，请重试。", "trace_id": trace}))
        except (httpx.HTTPError, ValidationError, sqlite3.Error):
            queue.put_nowait(
                event("error", {"message": "暂时无法回复，请重试。", "trace_id": trace})
            )
        finally:
            mark("total")
            logging.getLogger("aislepilot").info("stream request_id=%s timings_ms=%s", trace, first)
            streaming.reset(stream_token)
            sink.reset(token)
            queue.put_nowait(None)

    job = asyncio.create_task(produce())
    try:
        while (item := await queue.get()) is not None:
            yield item
        await job
    finally:
        job.cancel()
        await asyncio.gather(job, return_exceptions=True)


def stream_response(payload, request, service, visitor):
    return StreamingResponse(
        stream_events(
            service, payload, str(visitor) if visitor else None, request.state.request_id
        ),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


@router.post("/chat/stream", response_class=StreamingResponse)
async def stream(
    payload: ChatRequest, request: Request, service: Service, x_visitor: Visitor = None
):
    return stream_response(payload, request, service, x_visitor)


@router.post("/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest, request: Request, service: Service, x_visitor: Visitor = None):
    if "text/event-stream" in request.headers.get("accept", ""):
        return stream_response(payload, request, service, x_visitor)
    response = await service.reply(payload, str(x_visitor) if x_visitor else None)
    response.trace_id = request.state.request_id
    return response
