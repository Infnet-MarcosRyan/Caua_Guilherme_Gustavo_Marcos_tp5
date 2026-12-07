"""Agente SupportDesk com memória persistente entre sessões (SQLiteSession).

O agente tem as ferramentas `classify_customer_intent` (POST /classify) e
`get_prediction` (GET /predict/{id}, via requests com input Pydantic). O
histórico de cada `session_id` fica gravado em SQLite, então uma nova sessão
com o mesmo id retoma a conversa de onde parou.

Uso (a partir da raiz do repositório):
    python -m agent.demo_memoria
    python -m agent.demo_memoria --save-transcript agent/conversa_memoria.md
    python -m agent.demo_memoria --interactive --session-id cliente_alice
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
from typing import Sequence

from agents import Agent, Runner, SQLiteSession

from .demo_3_turns import _extract_tool_calls
from .support_agent import SupportDeskConfig, build_support_agent

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "conversas.db"
DEFAULT_SESSION_ID = "cliente_alice"
OTHER_SESSION_ID = "cliente_novo"

FIRST_SESSION_TURNS: tuple[str, ...] = (
    "Oi, sou a Alice. Abri o chamado 3 pedindo o cancelamento de uma compra. Pode ver se ele foi registrado certo?",
    "Isso. O pedido que quero cancelar é o 48213, comprei errado.",
)
RETURN_TURN = "Oi, voltei sobre o cancelamento. Você ainda tem aí o número do pedido que eu te passei?"
OTHER_SESSION_TURN = RETURN_TURN


async def run_turn(agent: Agent, session: SQLiteSession, user_text: str) -> dict[str, object]:
    """Executa um turno com a sessão (o SDK carrega e grava o histórico)."""
    result = await Runner.run(agent, user_text, session=session)
    tool_events = _extract_tool_calls(result.new_items)

    print(f"Cliente: {user_text}")
    for kind, detail in tool_events:
        print(f"[{kind}] {detail}")
    print(f"Agente: {result.final_output}\n")

    return {"user": user_text, "tools": tool_events, "assistant": str(result.final_output)}


async def run_session(
    config: SupportDeskConfig,
    session_id: str,
    db_path: Path,
    turns: Sequence[str],
    title: str,
    clear: bool = False,
) -> dict[str, object]:
    """Abre agente e sessão do zero, executa os turnos e fecha tudo ao final."""
    agent, client = build_support_agent(config=config)
    session = SQLiteSession(session_id, db_path)
    try:
        if clear:
            await session.clear_session()
        items_before = len(await session.get_items())

        print(f"=== {title} ===")
        print(f"session_id: {session_id} | itens no histórico ao abrir: {items_before}\n")
        executed = [await run_turn(agent, session, text) for text in turns]

        items_after = len(await session.get_items())
    finally:
        session.close()
        await client.aclose()

    return {
        "title": title,
        "session_id": session_id,
        "items_before": items_before,
        "items_after": items_after,
        "turns": executed,
    }


async def run_demo(db_path: Path = DEFAULT_DB_PATH) -> list[dict[str, object]]:
    """Conversa, retomada com o mesmo session_id e comparação com outro session_id."""
    config = SupportDeskConfig.from_env()
    return [
        await run_session(
            config,
            DEFAULT_SESSION_ID,
            db_path,
            FIRST_SESSION_TURNS,
            "Sessão 1",
            clear=True,
        ),
        await run_session(
            config,
            DEFAULT_SESSION_ID,
            db_path,
            (RETURN_TURN,),
            "Sessão 2: retomando a conversa (mesmo session_id)",
        ),
        await run_session(
            config,
            OTHER_SESSION_ID,
            db_path,
            (OTHER_SESSION_TURN,),
            "Sessão com outro session_id",
            clear=True,
        ),
    ]


async def run_interactive(session_id: str, db_path: Path = DEFAULT_DB_PATH) -> None:
    """Chat no terminal; ao reabrir com o mesmo session_id o agente lembra da conversa."""
    agent, client = build_support_agent()
    session = SQLiteSession(session_id, db_path)
    try:
        items = len(await session.get_items())
        print(
            f"Sessão '{session_id}' com {items} itens no histórico "
            "(digite 'sair' para encerrar)\n"
        )
        while True:
            user_text = input("Cliente: ").strip()
            if not user_text or user_text.lower() in {"sair", "exit", "quit"}:
                break
            result = await Runner.run(agent, user_text, session=session)
            for kind, detail in _extract_tool_calls(result.new_items):
                print(f"  [{kind}] {detail}")
            print(f"Agente: {result.final_output}\n")
    finally:
        session.close()
        await client.aclose()


def save_transcript_markdown(sessions: Sequence[dict[str, object]], output_path: Path) -> None:
    """Salva a demonstração executada em Markdown."""
    lines = ["# Demonstração de Memória entre Sessões: Agente SupportDesk (SQLiteSession)", ""]
    for entry in sessions:
        lines.append(f"## {entry['title']}")
        lines.append(
            f"`session_id`: `{entry['session_id']}` | itens no histórico ao abrir: "
            f"{entry['items_before']} | ao fechar: {entry['items_after']}"
        )
        lines.append("")
        for turn in entry["turns"]:
            lines.append(f"**Cliente:** {turn['user']}")
            lines.append("")
            tools = turn.get("tools") or []
            if tools:
                lines.append("**Chamadas de ferramenta:**")
                for kind, detail in tools:
                    lines.append(f"- `{kind}`: `{detail}`")
                lines.append("")
            lines.append(f"**Agente:** {turn['assistant']}")
            lines.append("")
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Agente SupportDesk com memória persistente entre sessões (SQLiteSession)."
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Inicia chat interativo no terminal em vez da demonstração padrão.",
    )
    parser.add_argument(
        "--session-id",
        default=DEFAULT_SESSION_ID,
        help="Identificador da sessão no modo interativo.",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=DEFAULT_DB_PATH,
        help="Arquivo SQLite onde o histórico das sessões é gravado.",
    )
    parser.add_argument(
        "--save-transcript",
        type=Path,
        default=None,
        help="Caminho opcional para salvar a demonstração executada em Markdown.",
    )
    args = parser.parse_args()

    if args.interactive:
        asyncio.run(run_interactive(args.session_id, args.db_path))
        return

    sessions = asyncio.run(run_demo(args.db_path))
    if args.save_transcript:
        save_transcript_markdown(sessions, args.save_transcript)
        print(f"Transcrição salva em {args.save_transcript}")


if __name__ == "__main__":
    main()
