"""Terminal chat, for testing the assistant. Run with `smartfit-chat --session 1`."""

import argparse
import asyncio
import logging

from smartfit_support.agents.intents import Intent
from smartfit_support.config import get_settings
from smartfit_support.graph.workflow import compile_graph
from smartfit_support.memory.checkpointer import open_checkpointer
from smartfit_support.service import SupportChatService

EXIT_COMMANDS = {"sair", "exit", "quit"}


async def chat_loop(session_id: str) -> None:
    assistant = get_settings().assistant_name
    async with open_checkpointer() as checkpointer:
        service = SupportChatService(compile_graph(checkpointer))
        print(f"Chat Smart Fit (sessão '{session_id}'). Digite 'sair' para encerrar.\n")

        while True:
            try:
                message = input("Você: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return
            if not message:
                continue
            if message.lower() in EXIT_COMMANDS:
                return

            async for event in service.stream(session_id, message):
                if event.type == "intent":
                    print(f"  [{Intent(event.data).label}]")
                    print(f"{assistant}: ", end="", flush=True)
                else:
                    print(event.data, end="", flush=True)
            print("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat de atendimento Smart Fit no terminal.")
    parser.add_argument("--session", default="terminal", help="ID da conversa (mantém a memória).")
    parser.add_argument("--verbose", action="store_true", help="Mostra os logs.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    asyncio.run(chat_loop(args.session))


if __name__ == "__main__":
    main()
