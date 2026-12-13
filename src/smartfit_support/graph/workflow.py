"""Support graph:

    START -> classify_intent -> general_support  -> END
                             -> personal_trainer -> END
                             -> off_topic        -> END
"""

from langchain_core.runnables import Runnable
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from smartfit_support.agents.intents import Intent
from smartfit_support.agents.router import create_router
from smartfit_support.agents.specialists import create_specialists
from smartfit_support.graph.nodes import make_router_node, make_specialist_node
from smartfit_support.graph.state import SupportState

ROUTER_NODE = "classify_intent"


def route_by_intent(state: SupportState) -> str:
    return state["intent"]


def build_workflow(
    router: Runnable | None = None,
    specialists: dict[Intent, Runnable] | None = None,
) -> StateGraph:
    router = router if router is not None else create_router()
    specialists = specialists if specialists is not None else create_specialists()

    missing = set(Intent) - specialists.keys()
    if missing:
        raise ValueError(f"Sem especialista para as intenções: {sorted(missing)}")

    graph = StateGraph(SupportState)
    graph.add_node(ROUTER_NODE, make_router_node(router))
    graph.add_edge(START, ROUTER_NODE)

    for intent, chain in specialists.items():
        graph.add_node(intent.value, make_specialist_node(chain))
        graph.add_edge(intent.value, END)

    graph.add_conditional_edges(ROUTER_NODE, route_by_intent, [i.value for i in specialists])
    return graph


def compile_graph(
    checkpointer: BaseCheckpointSaver | None = None,
    *,
    router: Runnable | None = None,
    specialists: dict[Intent, Runnable] | None = None,
) -> CompiledStateGraph:
    return build_workflow(router, specialists).compile(checkpointer=checkpointer)
