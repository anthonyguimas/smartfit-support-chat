import logging
from collections.abc import Awaitable, Callable, Sequence

from langchain_core.messages import AnyMessage, trim_messages
from langchain_core.runnables import Runnable

from smartfit_support.agents.intents import FALLBACK_INTENT, Intent
from smartfit_support.agents.router import RouteDecision
from smartfit_support.config import get_settings
from smartfit_support.graph.state import SupportState

logger = logging.getLogger(__name__)

Node = Callable[[SupportState], Awaitable[dict]]


def trim_history(messages: Sequence[AnyMessage]) -> list[AnyMessage]:
    """Keep only the latest messages, so the context sent to the LLM stays small.

    The full conversation stays saved in the checkpointer; only what goes to the model is cut.
    """
    return trim_messages(
        messages,
        strategy="last",
        max_tokens=get_settings().history_window,
        token_counter=len,
        start_on="human",
    )


def make_router_node(router: Runnable) -> Node:
    async def classify_intent(state: SupportState) -> dict:
        try:
            decision = await router.ainvoke({"messages": trim_history(state["messages"])})
        except Exception:
            logger.exception("Router failed, using fallback intent %s", FALLBACK_INTENT)
            decision = None
        intent: Intent = decision.intent if isinstance(decision, RouteDecision) else FALLBACK_INTENT
        logger.info("intent=%s", intent.value)
        return {"intent": intent.value}

    return classify_intent


def make_specialist_node(chain: Runnable) -> Node:
    async def answer(state: SupportState) -> dict:
        reply = await chain.ainvoke({"messages": trim_history(state["messages"])})
        return {"messages": [reply]}

    return answer
