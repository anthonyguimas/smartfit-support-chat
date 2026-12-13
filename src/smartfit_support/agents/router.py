"""Intent classifier: decides which specialist answers the customer's last message."""

from collections.abc import Sequence

from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import Runnable
from pydantic import BaseModel, Field

from smartfit_support.agents.intents import Intent
from smartfit_support.config import get_settings
from smartfit_support.llm import create_chat_models, with_fallbacks
from smartfit_support.prompts.router import ROUTER_SYSTEM_PROMPT


class RouteDecision(BaseModel):
    intent: Intent = Field(description="Categoria da última mensagem do cliente.")


ROUTER_PROMPT = ChatPromptTemplate.from_messages(
    [("system", ROUTER_SYSTEM_PROMPT), MessagesPlaceholder("messages")]
)


def create_router(models: Sequence[BaseChatModel] | None = None) -> Runnable:
    """Build the chain `{"messages": [...]}` -> `RouteDecision`."""
    if models is None:
        models = create_chat_models(get_settings().router_models)
    structured_models = [model.with_structured_output(RouteDecision) for model in models]
    return ROUTER_PROMPT | with_fallbacks(structured_models)
