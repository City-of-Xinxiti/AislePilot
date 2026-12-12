"""Chat API entry point; no model calls or synthetic assistant replies."""

from typing import Annotated

from fastapi import APIRouter, Depends, Request

from aislepilot.schemas.chat import ChatRequest, ChatResponse
from aislepilot.services.chat import ChatService

router = APIRouter(tags=["chat"])


def get_chat_service(request: Request) -> ChatService:
    return request.app.state.service


@router.post("/chat", response_model=ChatResponse)
async def chat(
    payload: ChatRequest,
    service: Annotated[ChatService, Depends(get_chat_service)],
) -> ChatResponse:
    return await service.reply(payload)
