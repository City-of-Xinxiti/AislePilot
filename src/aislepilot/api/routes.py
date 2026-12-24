"""Shopping chat and SSE endpoints."""

import asyncio
import json
import logging
import sqlite3
import time
from typing import Annotated
from uuid import UUID

import httpx
from fastapi import APIRouter, Depends, Header, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import Field, ValidationError

from aislepilot.events import sink, streaming
from aislepilot.integrations.identity import authenticate, principal
from aislepilot.schemas.catalog import ContractModel, NonEmptyText
from aislepilot.schemas.chat import ChatRequest, ChatResponse
from aislepilot.services.chat import ChatService

router = APIRouter(tags=["chat"], dependencies=[Depends(authenticate)])


def get_chat_service(request: Request) -> ChatService:
    return request.app.state.service


Service = Annotated[ChatService, Depends(get_chat_service)]
Visitor = Annotated[UUID | None, Header(alias="X-Aisle-Visitor")]


def event(name, data):
    return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def stream_events(service, payload, visitor, trace, key=None):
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
            response = (
                await service.reply(payload, visitor, key)
                if key
                else await service.reply(payload, visitor)
            )
            response.trace_id = trace
            if "delta" not in first:
                # Send the final, filtered reply in reading order.
                for start in range(0, len(response.reply), 12):
                    emit("delta", {"text": response.reply[start : start + 12]})
            if response.products:
                mark("products")
            queue.put_nowait(
                event("products", {"items": response.model_dump(mode="json")["products"]})
            )
            queue.put_nowait(
                event(
                    "done",
                    {
                        "reply": response.reply,
                        "session_id": response.session_id,
                        "request_id": response.request_id,
                        "trace_id": trace,
                        "warnings": response.warnings,
                    },
                )
            )
        except HTTPException as exc:
            queue.put_nowait(event("error", {"message": exc.detail, "trace_id": trace}))
        except (TimeoutError, httpx.TimeoutException):
            from aislepilot.events import emit as metric

            metric("timeout")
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


def retry_key(request):
    raw = request.headers.get("Idempotency-Key")
    if raw and len(raw) > 128:
        raise HTTPException(422, "请求编号过长。")
    return raw


def stream_response(payload, request, service, visitor):
    return StreamingResponse(
        stream_events(
            service,
            payload,
            str(visitor) if visitor else None,
            request.state.request_id,
            retry_key(request),
        ),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


@router.post("/chat/stream", response_class=StreamingResponse)
async def stream(
    payload: ChatRequest, request: Request, service: Service, x_visitor: Visitor = None
):
    return stream_response(payload, request, service, principal.get() or x_visitor)


@router.post("/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest, request: Request, service: Service, x_visitor: Visitor = None):
    x_visitor = principal.get() or x_visitor
    if "text/event-stream" in request.headers.get("accept", ""):
        return stream_response(payload, request, service, x_visitor)
    response = await service.reply(
        payload, str(x_visitor) if x_visitor else None, retry_key(request)
    )
    response.trace_id = request.state.request_id
    return response


class PreferenceEdit(ContractModel):
    id: NonEmptyText | None = None
    text: NonEmptyText = Field(max_length=160)
    ttl_days: int | None = Field(default=None, ge=1, le=3650)


def owner(service: Service, x_visitor: Visitor = None):
    x_visitor = principal.get() or x_visitor
    if not x_visitor:
        raise HTTPException(422, "请重新访问。")
    if not service.store.path:
        raise HTTPException(503, "暂时无法保存，请稍后重试。")
    return str(x_visitor)


Owner = Annotated[str, Depends(owner)]


@router.get("/preferences")
async def preferences(service: Service, visitor: Owner):
    return {"items": await service.store.preferences_for(visitor)}


@router.patch("/preferences")
async def edit_preference(payload: PreferenceEdit, service: Service, visitor: Owner):
    try:
        return {"items": await service.store.preferences_for(visitor, edit=payload)}
    except KeyError as exc:
        raise HTTPException(404, "偏好已删除。") from exc


@router.delete("/preferences/{preference_id}")
async def remove_preference(preference_id: str, service: Service, visitor: Owner):
    return {"items": await service.store.preferences_for(visitor, remove=preference_id)}


@router.delete("/sessions/{session_id}")
async def remove_session(session_id: str, service: Service, visitor: Owner):
    await service.store.forget(visitor, session_id)
    return {"deleted": True}
