"""HTTP API. Run with `smartfit-api` or `uvicorn smartfit_support.api.app:app --reload`."""

import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph

from smartfit_support.api.routes import router
from smartfit_support.config import get_settings
from smartfit_support.graph.workflow import compile_graph
from smartfit_support.memory.checkpointer import open_checkpointer
from smartfit_support.service import SupportChatService

GraphFactory = Callable[[BaseCheckpointSaver], CompiledStateGraph]


def create_app(graph_factory: GraphFactory = compile_graph, db_path: Path | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with open_checkpointer(db_path) as checkpointer:
            app.state.chat_service = SupportChatService(graph_factory(checkpointer))
            yield

    app = FastAPI(
        title="Atendimento Online Smart Fit",
        description=(
            f"Eu sou a {get_settings().assistant_name}, assistente virtual da Smart Fit. "
            "Aqui você pode encontrar respostas para suas principais dúvidas."
        ),
        lifespan=lifespan,
    )
    app.include_router(router)
    return app


app = create_app()


def run() -> None:
    import uvicorn

    logging.basicConfig(level=logging.INFO)
    settings = get_settings()
    uvicorn.run("smartfit_support.api.app:app", host=settings.api_host, port=settings.api_port)


if __name__ == "__main__":
    run()
