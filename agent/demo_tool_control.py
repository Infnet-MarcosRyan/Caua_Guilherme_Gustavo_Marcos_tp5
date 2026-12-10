"""Demonstração de `tool_use_behavior` e `tool_choice` no agente SupportDesk.

Cenário A: `tool_use_behavior="stop_on_first_tool"` encerra o ciclo logo após a
           ferramenta de classificação (sem 2ª chamada ao LLM).
Cenário B: `tool_choice="classify_customer_intent"` obriga o LLM a chamar a
           ferramenta, mesmo numa mensagem em que ele normalmente responderia direto.

Cada cenário roda "sem" e "com" a configuração, com a mesma mensagem, e mostra
quantas chamadas ao LLM foram feitas, quais ferramentas rodaram e a resposta final.

Uso (a partir da raiz do repositório, com agent/.env configurado e a API no ar):
    python -m agent.demo_tool_control
    python -m agent.demo_tool_control --save-transcript agent/comparativo_tool_control.md
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
from typing import Any

from agents import Runner

from .demo_3_turns import _extract_tool_calls
from .support_agent import SupportDeskConfig, build_support_agent

CLASSIFY_TOOL = "classify_customer_intent"

# Mensagem que exige classificação e resposta elaborada.
MSG_A = "Meu fone Bluetooth chegou ontem e não liga. Quero meu dinheiro de volta."
# Mensagem curta onde o modelo tende a responder direto, sem chamar ferramenta.
MSG_B = "Oi, tudo bem?"

# (rótulo, kwargs de build_support_agent, mensagem)
SCENARIOS: tuple[tuple[str, str, dict[str, Any], str], ...] = (
    ("A", "A1. SEM stop_on_first_tool (padrão: run_llm_again)", {}, MSG_A),
    (
        "A",
        "A2. COM tool_use_behavior='stop_on_first_tool'",
        {"tool_use_behavior": "stop_on_first_tool"},
        MSG_A,
    ),
    ("B", "B1. SEM tool_choice (modelo decide)", {}, MSG_B),
    (
        "B",
        f"B2. COM tool_choice='{CLASSIFY_TOOL}'",
        {"tool_choice": CLASSIFY_TOOL},
        MSG_B,
    ),
)


async def run_scenario(title: str, agent_kwargs: dict[str, Any], message: str) -> dict[str, Any]:
    config = SupportDeskConfig.from_env()
    agent, client = build_support_agent(config=config, **agent_kwargs)
    try:
        result = await Runner.run(agent, message)
    finally:
        await client.aclose()

    tools = _extract_tool_calls(result.new_items)
    return {
        "title": title,
        "message": message,
        "config": agent_kwargs,
        "llm_calls": len(result.raw_responses),
        "tools": tools,
        "final_output": str(result.final_output),
    }


def print_run(run: dict[str, Any]) -> None:
    print(f"=== {run['title']} ===")
    print(f"Cliente: {run['message']}")
    print(f"Chamadas ao LLM: {run['llm_calls']}")
    for kind, detail in run["tools"]:
        print(f"  [{kind}] {detail}")
    print(f"final_output: {run['final_output']}\n")


def save_markdown(runs: list[dict[str, Any]], output_path: Path) -> None:
    lines = ["# Comparativo: tool_use_behavior e tool_choice (executado)", ""]
    for run in runs:
        lines += [f"## {run['title']}", "", f"**Cliente:** {run['message']}", ""]
        lines.append(f"- Chamadas ao LLM: **{run['llm_calls']}**")
        if run["tools"]:
            lines.append("- Ferramentas:")
            for kind, detail in run["tools"]:
                lines.append(f"  - `{kind}`: `{detail}`")
        else:
            lines.append("- Ferramentas: nenhuma")
        lines += ["", f"**final_output:** {run['final_output']}", ""]
    output_path.write_text("\n".join(lines), encoding="utf-8")


async def run_all() -> list[dict[str, Any]]:
    runs = []
    for _group, title, kwargs, message in SCENARIOS:
        run = await run_scenario(title, kwargs, message)
        print_run(run)
        runs.append(run)
    return runs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--save-transcript", type=Path, default=None)
    args = parser.parse_args()

    runs = asyncio.run(run_all())
    if args.save_transcript:
        save_markdown(runs, args.save_transcript)
        print(f"Transcrição salva em {args.save_transcript}")


if __name__ == "__main__":
    main()
