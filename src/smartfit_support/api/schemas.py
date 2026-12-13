from typing import Literal

from pydantic import BaseModel, Field

from smartfit_support.agents.intents import Intent


class ChatRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=128, examples=["cliente-123"])
    message: str = Field(min_length=1, max_length=4000, examples=["Como cancelo meu plano?"])


class ChatResponse(BaseModel):
    session_id: str
    intent: Intent
    answer: str


class HistoryItem(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class HistoryResponse(BaseModel):
    session_id: str
    messages: list[HistoryItem]
