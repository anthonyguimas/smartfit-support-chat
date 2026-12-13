"""Specialist agents: one per intent, each with its own system prompt.

To add a specialist: add a value to `Intent`, write its prompt in `prompts/` and register it in
`SYSTEM_PROMPTS`. The graph creates a node for it automatically.
"""

from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import Runnable

from smartfit_support.agents.intents import Intent
from smartfit_support.config import get_settings
from smartfit_support.knowledge.loader import load_faq
from smartfit_support.llm import create_chat_models, with_fallbacks
from smartfit_support.prompts.general_support import GENERAL_SUPPORT_SYSTEM_PROMPT
from smartfit_support.prompts.off_topic import OFF_TOPIC_SYSTEM_PROMPT
from smartfit_support.prompts.personal_trainer import PERSONAL_TRAINER_SYSTEM_PROMPT

SYSTEM_PROMPTS: dict[Intent, str] = {
    Intent.GENERAL_SUPPORT: GENERAL_SUPPORT_SYSTEM_PROMPT,
    Intent.PERSONAL_TRAINER: PERSONAL_TRAINER_SYSTEM_PROMPT,
    Intent.OFF_TOPIC: OFF_TOPIC_SYSTEM_PROMPT,
}


def build_prompt(intent: Intent) -> ChatPromptTemplate:
    template = ChatPromptTemplate.from_messages(
        [("system", SYSTEM_PROMPTS[intent]), MessagesPlaceholder("messages")]
    )
    variables = {"assistant_name": get_settings().assistant_name}
    if "faq" in template.input_variables:
        variables["faq"] = load_faq()
    return template.partial(**variables)


def create_specialists(model: BaseChatModel | Runnable | None = None) -> dict[Intent, Runnable]:
    """Build one chain `{"messages": [...]}` -> `AIMessage` per intent."""
    if model is None:
        model = with_fallbacks(create_chat_models(get_settings().chat_models))
    return {intent: build_prompt(intent) | model for intent in Intent}
