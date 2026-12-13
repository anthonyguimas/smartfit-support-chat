import json
import logging
from collections.abc import AsyncIterator
from dataclasses import asdict
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse

from smartfit_support.api.schemas import ChatRequest, ChatResponse, HistoryItem, HistoryResponse
from smartfit_support.service import SupportChatService

logger = logging.getLogger(__name__)

router = APIRouter()

LLM_ERROR_MESSAGE = "Não foi possível gerar a resposta agora. Tente novamente em instantes."


def get_chat_service(request: Request) -> SupportChatService:
    return request.app.state.chat_service


ChatService = Annotated[SupportChatService, Depends(get_chat_service)]


@router.get("/health", tags=["health"])
async def health() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/chat", response_model=ChatResponse, tags=["chat"])
async def chat(body: ChatRequest, service: ChatService) -> ChatResponse:
    try:
        reply = await service.ask(body.session_id, body.message)
    except Exception as error:
        logger.exception("Chat failed for session %s", body.session_id)
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, LLM_ERROR_MESSAGE) from error
    return ChatResponse(**asdict(reply))


@router.post("/chat/stream", tags=["chat"])
async def chat_stream(body: ChatRequest, service: ChatService) -> StreamingResponse:
    """Server-Sent Events: `intent`, then one `token` event per chunk, then `end` (or `error`)."""

    async def events() -> AsyncIterator[str]:
        try:
            async for event in service.stream(body.session_id, body.message):
                yield _sse(asdict(event))
            yield _sse({"type": "end", "data": ""})
        except Exception:
            logger.exception("Chat stream failed for session %s", body.session_id)
            yield _sse({"type": "error", "data": LLM_ERROR_MESSAGE})

    return StreamingResponse(events(), media_type="text/event-stream")


@router.get("/chat/{session_id}/history", response_model=HistoryResponse, tags=["chat"])
async def history(session_id: str, service: ChatService) -> HistoryResponse:
    messages = await service.history(session_id)
    return HistoryResponse(
        session_id=session_id,
        messages=[HistoryItem(**asdict(message)) for message in messages],
    )


@router.delete("/chat/{session_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["chat"])
async def reset(session_id: str, service: ChatService) -> None:
    await service.reset(session_id)


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
