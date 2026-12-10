"""Testes determinísticos de tool_use_behavior e tool_choice (sem LLM real).

Usa um modelo falso que imita o comportamento relevante de um LLM:
- só chama a ferramenta de classificação sozinho quando a mensagem é um relato;
- chama a ferramenta sempre que `model_settings.tool_choice` a exige;
- depois de ver a saída da ferramenta, redige uma resposta em texto.
O SDK (loop do Runner) é o real, então os testes validam o que o SDK faz de fato.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
from agents import Runner, set_tracing_disabled
from agents.items import ModelResponse
from agents.models.interface import Model
from agents.usage import Usage
from openai.types.responses import (
    ResponseFunctionToolCall,
    ResponseOutputMessage,
    ResponseOutputText,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent.support_agent import SupportDeskConfig, build_support_agent  # noqa: E402

set_tracing_disabled(True)

TOOL = "classify_customer_intent"
COMPLAINT = "Meu fone não liga, quero reembolso."
GREETING = "Oi, tudo bem?"


class _ScriptedModel(Model):
    def __init__(self) -> None:
        self.seen_tool_choice: list[Any] = []

    async def get_response(self, system_instructions, input, model_settings, tools,
                           output_schema, handoffs, tracing, *, previous_response_id=None,
                           conversation_id=None, prompt=None) -> ModelResponse:
        n = len(self.seen_tool_choice) + 1
        self.seen_tool_choice.append(model_settings.tool_choice)
        items = input if isinstance(input, list) else [{"role": "user", "content": input}]
        tool_done = any(i.get("type") == "function_call_output" for i in items)
        user_text = next(
            (i["content"] for i in items if i.get("role") == "user"), ""
        )

        forced = model_settings.tool_choice == TOOL
        wants_tool = not tool_done and (forced or user_text == COMPLAINT)
        if wants_tool:
            out = ResponseFunctionToolCall(
                id=f"fc_{n}", call_id=f"call_{n}", type="function_call",
                name=TOOL, arguments=json.dumps({"text": user_text}),
            )
        else:
            text = "Olá! Como posso ajudar?" if not tool_done else "Entendi, vou abrir o reembolso."
            out = ResponseOutputMessage(
                id=f"msg_{n}", type="message", role="assistant", status="completed",
                content=[ResponseOutputText(type="output_text", text=text, annotations=[])],
            )
        return ModelResponse(output=[out], usage=Usage(), response_id=f"resp_{n}")

    def stream_response(self, *a, **k):  # pragma: no cover
        raise NotImplementedError


def _transport() -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/classify":
            return httpx.Response(200, json={"intent": "Refund Request", "probability": 0.93})
        return httpx.Response(404)

    return httpx.MockTransport(handler)


async def _run(message: str, **kwargs: Any):
    model = _ScriptedModel()
    cfg = SupportDeskConfig(
        api_url="http://testserver", username=None, password=None,
        jwt_token="tok", groq_api_key=None,
    )
    agent, client = build_support_agent(config=cfg, model=model, transport=_transport(), **kwargs)
    try:
        result = await Runner.run(agent, message)
    finally:
        await client.aclose()
    return result, model


# ---- (a) tool_use_behavior -------------------------------------------------

@pytest.mark.asyncio
async def test_default_runs_llm_again_after_tool():
    result, model = await _run(COMPLAINT)
    assert len(result.raw_responses) == 2  # tool call + resposta redigida
    assert result.final_output == "Entendi, vou abrir o reembolso."


@pytest.mark.asyncio
async def test_stop_on_first_tool_ends_loop_after_classification():
    result, model = await _run(COMPLAINT, tool_use_behavior="stop_on_first_tool")
    assert len(result.raw_responses) == 1  # LLM não é chamado de novo
    assert json.loads(result.final_output) == {"intent": "Refund Request", "probability": 0.93}


# ---- (b) tool_choice -------------------------------------------------------

@pytest.mark.asyncio
async def test_without_tool_choice_model_may_skip_tool():
    result, model = await _run(GREETING)
    assert model.seen_tool_choice == [None]
    assert not any(i.type == "tool_call_item" for i in result.new_items)
    assert result.final_output == "Olá! Como posso ajudar?"


@pytest.mark.asyncio
async def test_tool_choice_forces_classification_tool():
    result, model = await _run(GREETING, tool_choice=TOOL)
    assert model.seen_tool_choice[0] == TOOL
    names = [i.raw_item.name for i in result.new_items if i.type == "tool_call_item"]
    assert names == [TOOL]


@pytest.mark.asyncio
async def test_tool_choice_is_reset_after_first_tool_call():
    # reset_tool_choice=True (padrão): 2ª chamada ao LLM volta ao modo automático.
    _, model = await _run(GREETING, tool_choice=TOOL)
    assert model.seen_tool_choice == [TOOL, None]


@pytest.mark.asyncio
async def test_forced_choice_plus_stop_on_first_tool_is_deterministic_classifier():
    result, model = await _run(
        GREETING, tool_choice=TOOL, tool_use_behavior="stop_on_first_tool"
    )
    assert len(result.raw_responses) == 1
    assert json.loads(result.final_output)["intent"] == "Refund Request"
