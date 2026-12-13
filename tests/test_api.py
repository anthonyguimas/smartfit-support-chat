import json

import pytest
from fastapi.testclient import TestClient

from smartfit_support.api.app import create_app


@pytest.fixture
def client(graph_factory, tmp_path):
    app = create_app(graph_factory=graph_factory, db_path=tmp_path / "memory.db")
    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_chat_answers_and_saves_history(client):
    response = client.post("/chat", json={"session_id": "c1", "message": "Como cancelo meu plano?"})

    assert response.status_code == 200
    assert response.json() == {
        "session_id": "c1",
        "intent": "general_support",
        "answer": "resposta de general_support",
    }
    history = client.get("/chat/c1/history").json()["messages"]
    assert history == [
        {"role": "user", "content": "Como cancelo meu plano?"},
        {"role": "assistant", "content": "resposta de general_support"},
    ]


def test_history_survives_restart(graph_factory, tmp_path):
    db_path = tmp_path / "memory.db"
    with TestClient(create_app(graph_factory=graph_factory, db_path=db_path)) as first:
        first.post("/chat", json={"session_id": "c1", "message": "Oi"})

    with TestClient(create_app(graph_factory=graph_factory, db_path=db_path)) as second:
        assert len(second.get("/chat/c1/history").json()["messages"]) == 2


def test_chat_stream_sends_intent_then_tokens(client):
    with client.stream("POST", "/chat/stream", json={"session_id": "c1", "message": "Quero um treino"}) as response:
        events = [json.loads(line[len("data: "):]) for line in response.iter_lines() if line]

    assert events[0] == {"type": "intent", "data": "personal_trainer"}
    assert "".join(e["data"] for e in events if e["type"] == "token") == "resposta de personal_trainer"
    assert events[-1]["type"] == "end"


def test_delete_resets_session(client):
    client.post("/chat", json={"session_id": "c1", "message": "Oi"})

    assert client.delete("/chat/c1").status_code == 204
    assert client.get("/chat/c1/history").json()["messages"] == []


def test_rejects_empty_message(client):
    assert client.post("/chat", json={"session_id": "c1", "message": ""}).status_code == 422
