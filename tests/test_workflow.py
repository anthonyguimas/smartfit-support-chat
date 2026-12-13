import pytest
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableLambda

from smartfit_support.agents.intents import Intent
from smartfit_support.agents.specialists import build_prompt
from smartfit_support.config import get_settings
from smartfit_support.graph.workflow import build_workflow
from smartfit_support.service import SupportChatService


@pytest.mark.parametrize(
    ("message", "intent"),
    [
        ("Quais planos vocês têm?", Intent.GENERAL_SUPPORT),
        ("Monta um treino de pernas pra mim?", Intent.PERSONAL_TRAINER),
        ("Você entende de astrologia?", Intent.OFF_TOPIC),
    ],
)
async def test_routes_message_to_matching_specialist(graph_factory, message, intent):
    service = SupportChatService(graph_factory())

    reply = await service.ask("s1", message)

    assert reply.intent is intent
    assert reply.answer == f"resposta de {intent.value}"


async def test_keeps_one_history_per_session(graph_factory):
    service = SupportChatService(graph_factory())

    await service.ask("ana", "Oi!")
    await service.ask("ana", "Quais planos vocês têm?")
    await service.ask("bruno", "Oi!")

    assert [m.role for m in await service.history("ana")] == ["user", "assistant"] * 2
    assert len(await service.history("bruno")) == 2


async def test_sends_only_the_latest_messages_to_the_llm(graph_factory, echo_model):
    service = SupportChatService(graph_factory())
    window = get_settings().history_window

    for turn in range(window):
        await service.ask("s1", f"Oi {turn}")

    last_call = echo_model.calls[-1]
    conversation = [m for m in last_call if not isinstance(m, SystemMessage)]
    assert len(conversation) <= window
    assert isinstance(conversation[0], HumanMessage)
    assert conversation[-1].text == f"Oi {window - 1}"


async def test_falls_back_to_general_support_when_router_fails(graph_factory):
    def broken_router(_):
        raise RuntimeError("LLM fora do ar")

    service = SupportChatService(graph_factory(router=RunnableLambda(broken_router)))

    reply = await service.ask("s1", "Oi!")

    assert reply.intent is Intent.GENERAL_SUPPORT


async def test_reset_clears_the_session(graph_factory):
    service = SupportChatService(graph_factory())
    await service.ask("s1", "Oi!")

    await service.reset("s1")

    assert await service.history("s1") == []


def test_requires_a_specialist_for_every_intent():
    with pytest.raises(ValueError, match="off_topic"):
        build_workflow(router=RunnableLambda(lambda _: None), specialists={
            Intent.GENERAL_SUPPORT: RunnableLambda(lambda _: None),
            Intent.PERSONAL_TRAINER: RunnableLambda(lambda _: None),
        })


def test_general_support_prompt_includes_faq_and_assistant_name():
    system = build_prompt(Intent.GENERAL_SUPPORT).format_messages(messages=[])[0].text

    assert "Como cancelo meu plano?" in system
    assert get_settings().assistant_name in system
