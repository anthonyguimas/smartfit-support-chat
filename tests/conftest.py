"""Test doubles: a keyword router and a fake chat model, so tests need no API key."""

from collections.abc import Iterator
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver

from smartfit_support.agents.intents import Intent
from smartfit_support.agents.router import RouteDecision
from smartfit_support.agents.specialists import create_specialists
from smartfit_support.graph.workflow import compile_graph


def keyword_router(payload: dict) -> RouteDecision:
    text = payload["messages"][-1].text.lower()
    if "treino" in text:
        return RouteDecision(intent=Intent.PERSONAL_TRAINER)
    if "plano" in text:
        return RouteDecision(intent=Intent.GENERAL_SUPPORT)
    return RouteDecision(intent=Intent.OFF_TOPIC)


class SpecialistEchoModel(BaseChatModel):
    """Answers with the name of the specialist whose system prompt it received."""

    calls: list[list[BaseMessage]] = []

    @property
    def _llm_type(self) -> str:
        return "specialist-echo"

    def _answer(self, messages: list[BaseMessage]) -> str:
        self.calls.append(messages)
        system = next(m.text for m in messages if isinstance(m, SystemMessage))
        if "<faq>" in system:
            specialist = Intent.GENERAL_SUPPORT
        elif "personal trainer" in system:
            specialist = Intent.PERSONAL_TRAINER
        else:
            specialist = Intent.OFF_TOPIC
        return f"resposta de {specialist.value}"

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs: Any) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self._answer(messages)))])

    def _stream(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs: Any) -> Iterator[ChatGenerationChunk]:
        for index, word in enumerate(self._answer(messages).split(" ")):
            token = word if index == 0 else f" {word}"
            chunk = ChatGenerationChunk(message=AIMessageChunk(content=token))
            if run_manager:
                run_manager.on_llm_new_token(token, chunk=chunk)
            yield chunk


@pytest.fixture
def echo_model() -> SpecialistEchoModel:
    return SpecialistEchoModel(calls=[])


@pytest.fixture
def graph_factory(echo_model):
    def factory(checkpointer=None, router=None):
        return compile_graph(
            checkpointer if checkpointer is not None else InMemorySaver(),
            router=router or RunnableLambda(keyword_router),
            specialists=create_specialists(model=echo_model),
        )

    return factory
