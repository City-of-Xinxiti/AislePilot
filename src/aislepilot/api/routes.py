"""Shopping chat API."""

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
    request: Request,
    service: Annotated[ChatService, Depends(get_chat_service)],
) -> ChatResponse:
    response = await service.reply(payload)
    response.trace_id = request.state.request_id
    return response
