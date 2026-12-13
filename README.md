# smartfit-support-chat

Chatbot de atendimento para a Smart Fit, feito com LangGraph e Gemini.

Cada mensagem passa primeiro por um classificador, que decide quem responde: o atendimento geral (que responde com base na FAQ da academia), o personal trainer (dúvidas de treino e exercícios) ou uma resposta padrão para saudações e assuntos fora do tema. O histórico de cada conversa fica salvo em SQLite.

O projeto começou como alguns scripts com chains do LangChain usando OpenAI. Depois reorganizei tudo em um pacote, troquei o modelo para o Gemini, passei o fluxo para o LangGraph e criei uma API com FastAPI.

## Como rodar

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env   # coloque sua GEMINI_API_KEY
```

```bash
smartfit-chat   # chat no terminal
smartfit-api    # API em http://localhost:8080/docs
pytest          # testes
```

## API

- `POST /chat`: recebe `session_id` e `message` e devolve a resposta
- `POST /chat/stream`: a mesma coisa, mas com a resposta em streaming
- `GET /chat/{session_id}/history`: histórico da conversa
- `DELETE /chat/{session_id}`: apaga a conversa
