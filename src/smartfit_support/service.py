"""Chat use cases, shared by the API and the terminal chat."""

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Literal

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph

from smartfit_support.agents.intents import Intent
from smartfit_support.graph.workflow import ROUTER_NODE


@dataclass(frozen=True)
class ChatReply:
    session_id: str
    intent: Intent
    answer: str


@dataclass(frozen=True)
class StreamEvent:
    type: Literal["intent", "token"]
    data: str


@dataclass(frozen=True)
class HistoryMessage:
    role: Literal["user", "assistant"]
    content: str


class SupportChatService:
    def __init__(self, graph: CompiledStateGraph) -> None:
        if graph.checkpointer is None:
            raise ValueError("O grafo precisa de um checkpointer para guardar as conversas.")
        self._graph = graph

    @staticmethod
    def _config(session_id: str) -> RunnableConfig:
        return {"configurable": {"thread_id": session_id}}

    @staticmethod
    def _input(message: str) -> dict:
        return {"messages": [HumanMessage(content=message)]}

    async def ask(self, session_id: str, message: str) -> ChatReply:
        state = await self._graph.ainvoke(self._input(message), self._config(session_id))
        return ChatReply(
            session_id=session_id,
            intent=Intent(state["intent"]),
            answer=state["messages"][-1].text,
        )

    async def stream(self, session_id: str, message: str) -> AsyncIterator[StreamEvent]:
        """Yield the chosen intent first, then the answer token by token."""
        async for mode, chunk in self._graph.astream(
            self._input(message),
            self._config(session_id),
            stream_mode=["updates", "messages"],
        ):
            if mode == "updates" and ROUTER_NODE in chunk:
                yield StreamEvent(type="intent", data=chunk[ROUTER_NODE]["intent"])
            elif mode == "messages":
                message_chunk, metadata = chunk

                if metadata.get("langgraph_node") != ROUTER_NODE and message_chunk.text:
                    yield StreamEvent(type="token", data=message_chunk.text)

    async def history(self, session_id: str) -> list[HistoryMessage]:
        snapshot = await self._graph.aget_state(self._config(session_id))
        roles = {"human": "user", "ai": "assistant"}
        return [
            HistoryMessage(role=roles[message.type], content=message.text)
            for message in snapshot.values.get("messages", [])
            if message.type in roles
        ]

    async def reset(self, session_id: str) -> None:
        await self._graph.checkpointer.adelete_thread(session_id)
