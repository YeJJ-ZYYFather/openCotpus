from __future__ import annotations

import asyncio
import sys

from prompt_toolkit import PromptSession
from prompt_toolkit.history import InMemoryHistory
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.text import Text

from agent.agent import Agent
from agent.common.config import settings
from agent.common.logger import setup_logger
from agent.memory import create_memory
from agent.model import create_llm
from agent.observability import setup_observability
from agent.tools import FileTool, ShellTool, ToolRegistry

console = Console()

_BANNER = """
╔═══════════════════════════════════╗
║      openCotpus  v0.1.0          ║
║   Agent for Chinese IM  🤖        ║
╚═══════════════════════════════════╝
Commands: /clear  /history  /exit
"""

_COMMANDS = {
    "/exit": "Exit the session",
    "/clear": "Clear conversation history",
    "/history": "Show conversation history",
    "/help": "Show available commands",
}


def _build_agent(session_id: str) -> Agent:
    settings.ensure_dirs()
    setup_logger(settings.observability_console_level)
    setup_observability()

    llm = create_llm()
    memory = create_memory()
    registry = ToolRegistry()
    registry.register(ShellTool())
    registry.register(FileTool())

    return Agent(
        llm=llm,
        memory=memory,
        tool_registry=registry,
        session_id=session_id,
    )


async def _run_cli() -> None:
    import uuid
    session_id = str(uuid.uuid4())[:8]
    agent = _build_agent(session_id)

    console.print(Panel(_BANNER, border_style="cyan", expand=False))
    console.print(f"Session: [bold cyan]{session_id}[/]  Model: [bold]{agent.llm.model_id}[/]\n")

    prompt_session: PromptSession = PromptSession(history=InMemoryHistory())

    while True:
        try:
            user_input: str = await prompt_session.prompt_async("You > ")
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Goodbye![/]")
            break

        user_input = user_input.strip()
        if not user_input:
            continue

        # Built-in commands
        if user_input.startswith("/"):
            cmd = user_input.lower().split()[0]
            if cmd == "/exit":
                console.print("[dim]Goodbye![/]")
                break
            elif cmd == "/clear":
                agent.memory.clear(session_id=agent.session_id)
                console.print("[green]History cleared.[/]")
            elif cmd == "/history":
                msgs = agent.memory.get_history(session_id=agent.session_id, limit=20)
                if not msgs:
                    console.print("[dim]No history yet.[/]")
                else:
                    for m in msgs:
                        role_color = "cyan" if m.role == "user" else "green"
                        console.print(f"[{role_color}]{m.role}[/]: {m.content[:200]}")
            elif cmd == "/help":
                for c, desc in _COMMANDS.items():
                    console.print(f"  [bold]{c}[/]  {desc}")
            else:
                console.print(f"[yellow]Unknown command: {cmd}[/]")
            continue

        # Chat
        console.print()
        with console.status("[cyan]Thinking...[/]", spinner="dots"):
            try:
                response = await agent.chat(user_input)
            except Exception as e:
                console.print(f"[red]Error: {e}[/]")
                continue

        console.print(Panel(Markdown(response), title="[green]openCotpus[/]", border_style="green"))
        console.print()


def main() -> None:
    asyncio.run(_run_cli())


if __name__ == "__main__":
    main()
