# Agente Autônomo SupportDesk (TP4 — Item 4)

Agente de atendimento ao cliente implementado com **OpenAI Agents SDK** (`Agent`, `Runner.run`, `@function_tool`) integrado ao modelo **Groq (`openai/gpt-oss-20b`)** e à rota protegida `POST /classify` da API FastAPI.

## Arquitetura

- [`support_agent.py`](support_agent.py):
  - `CUSTOMER_SUPPORT_SYSTEM_PROMPT`: define o papel de atendimento ao cliente, obriga a classificação prévia via ferramenta e orienta o tratamento das 5 intenções (`Refund Request`, `Technical Issue`, `Cancellation Request`, `Product Inquiry`, `Billing Inquiry`), além de pedir esclarecimento quando `probability < 0.50`.
  - `SupportDeskClient`: cliente HTTP assíncrono que autentica em `POST /auth/token`, mantém o JWT em cache dentro da validade (evitando atingir o rate limit de `10 req/min` do login) e renova automaticamente caso receba `HTTP 401`.
  - `classify_customer_intent` (`@function_tool`): envia o texto do usuário para `POST /classify` com `Authorization: Bearer <token>` e devolve `{"intent", "probability"}`.
  - `get_prediction` (`@function_tool`): recebe o modelo Pydantic `PredictionLookupInput` (`prediction_id`) e consulta uma predição já registrada em `GET /predict/{id}` com `requests`. Se a API responder 404, devolve uma mensagem de erro ao agente.
  - `build_groq_model`: instancia `AsyncOpenAI` (`GROQ_BASE_URL` / `LLM_BASE_URL`) + `OpenAIChatCompletionsModel` (padrão `openai/gpt-oss-20b` na Groq, ou modelo local no Ollama via `LLM_*`) e desabilita o tracing para a OpenAI (`set_tracing_disabled(True)`).
- [`demo_3_turns.py`](demo_3_turns.py): executa uma conversa contínua de **3 turnos** com `Runner.run` preservando o histórico via `result.to_input_list()`.
- [`conversa_3_turnos.md`](conversa_3_turnos.md): transcrição executada ao vivo dos 3 turnos chamando a API em produção (`https://supportdesk-api.marcosryan.com/classify`).
- [`demo_memoria.py`](demo_memoria.py): agente com memória em `SQLiteSession`,arquivo `agent/conversas.db`. A demonstração padrão conversa na sessão `cliente_alice`, fecha, abre uma nova sessão com o mesmo `session_id` e compara com outro `session_id`. No modo interativo, a conversa continua ao reabrir o script com o mesmo `--session-id`.
- [`conversa_memoria.md`](conversa_memoria.md): transcrição executada da demonstração de memória contra a API local (`http://localhost:8000`).

## Configuração e execução

1. Instale as dependências no ambiente virtual (a partir da raiz do repositório):

```bash
pip install -r agent/requirements.txt
```

2. Crie `agent/.env` a partir de [`agent/.env.example`](.env.example) e preencha `GROQ_API_KEY` (ou `LLM_API_KEY` / `LLM_BASE_URL` / `LLM_MODEL` para usar Ollama local) e as credenciais da API (`SUPPORTDESK_API_USERNAME` / `SUPPORTDESK_API_PASSWORD`):

```bash
cp agent/.env.example agent/.env
```

3. Com a API FastAPI rodando (local em `http://localhost:8000` ou em produção em `https://supportdesk-api.marcosryan.com`), execute os 3 turnos:

```bash
python -m agent.demo_3_turns --save-transcript agent/conversa_3_turnos.md
```

Para conversar interativamente:

```bash
python -m agent.demo_3_turns --interactive
```

Para a demonstração de memória entre sessões (SQLiteSession) e o chat com memória persistente:

```bash
python -m agent.demo_memoria --save-transcript agent/conversa_memoria.md
python -m agent.demo_memoria --interactive --session-id cliente_alice
```

## Roteiro dos 3 turnos de demonstração

| Turno | Mensagem do cliente | Chamada esperada (`POST /classify`) | Comportamento do agente |
|---|---|---|---|
| **1** | *"Olá! Meu fone Bluetooth chegou ontem, mas não liga e a luz de carga nem acende."* | `classify_customer_intent` → `/classify` | Classifica a intenção/probabilidade, acolhe o relato e orienta diagnóstico inicial ou coleta de dados. |
| **2** | *"Já testei dois cabos USB-C diferentes e deixei 1 hora na tomada, sem sinal de vida. Quero meu dinheiro de volta."* | `classify_customer_intent` → `/classify` | Mantém o contexto do fone com defeito do Turno 1 e conduz o fluxo de reembolso/devolução. |
| **3** | *"Obrigado! Antes de finalizar o reembolso, também notei duas cobranças na minha fatura do cartão. Como verifico isso?"* | `classify_customer_intent` → `/classify` | Reutiliza o JWT em cache sem relogar desnecessariamente e trata a dúvida de faturamento sem perder o histórico do reembolso. |

## Controle do ciclo de ferramentas: `tool_use_behavior` e `tool_choice`

`build_support_agent` aceita três parâmetros opcionais que são repassados ao `Agent`:

| Parâmetro | Vai para | Padrão |
|---|---|---|
| `tool_use_behavior` | `Agent(tool_use_behavior=...)` | `"run_llm_again"` |
| `tool_choice` | `Agent(model_settings=ModelSettings(tool_choice=...))` | `None` (modelo decide) |
| `reset_tool_choice` | `Agent(reset_tool_choice=...)` | `True` |

Sem passar nada, o comportamento é idêntico ao das entregas anteriores.

### (a) `tool_use_behavior="stop_on_first_tool"`

```python
agent, client = build_support_agent(tool_use_behavior="stop_on_first_tool")
```

| | Sem (padrão `run_llm_again`) | Com `stop_on_first_tool` |
|---|---|---|
| Fluxo | LLM → `classify_customer_intent` → **LLM de novo** → texto | LLM → `classify_customer_intent` → **fim** |
| Chamadas ao LLM | 2 | 1 |
| `final_output` | Resposta redigida ao cliente, seguindo o roteiro por intenção do system prompt | Saída bruta da ferramenta: `{"intent": "Refund Request", "probability": 0.93}` |
| Custo / latência | Maior (2 chamadas) | Menor (1 chamada) |
| Uso adequado | Atendimento conversacional | Roteamento/triagem: o chamador só quer a intenção |

Cuidados: o agente tem **duas** ferramentas, então "primeira ferramenta" é qualquer uma (`classify_customer_intent` ou `get_prediction`); as regras do system prompt para responder por intenção deixam de ser aplicadas, porque o LLM nunca vê a saída; e se o modelo emitir chamadas paralelas, vale a primeira. Para parar apenas em uma ferramenta específica, o SDK aceita `{"stop_at_tool_names": ["classify_customer_intent"]}`.

### (b) `tool_choice="classify_customer_intent"`

```python
agent, client = build_support_agent(tool_choice="classify_customer_intent")
```

| | Sem (`None`, modelo decide) | Com `tool_choice` = nome da ferramenta |
|---|---|---|
| Mensagem "Oi, tudo bem?" | O modelo pode responder direto, **sem** classificar | O modelo **é obrigado** a chamar `classify_customer_intent` |
| Garantia de classificação | Só via instrução no prompt (o modelo pode ignorar) | Garantida pela API, vale mesmo se o prompt for ignorado |
| Efeito colateral | Nenhum | Classifica também mensagens sem intenção (saudações), gerando chamada à API e ruído |

Valores aceitos: `"auto"`, `"required"` (qualquer ferramenta), `"none"` (proíbe) ou o nome de uma ferramenta. Por padrão `reset_tool_choice=True`: após a primeira chamada de ferramenta o SDK volta a `tool_choice` automático, senão `tool_choice` forçado + `run_llm_again` ficaria num laço chamando a ferramenta para sempre. Os testes confirmam essa sequência (`[classify_customer_intent, None]`). Com `tool_choice` forçado e `stop_on_first_tool` juntos, o agente vira um classificador determinístico: sempre 1 chamada ao LLM, sempre 1 chamada a `/classify`.

### Como reproduzir

```bash
python -m agent.demo_tool_control --save-transcript agent/comparativo_tool_control.md   # LLM real (precisa de agent/.env e da API no ar)
python -m pytest agent/tests/test_tool_control.py -v                                   # determinístico, sem LLM
```

[`demo_tool_control.py`](demo_tool_control.py) roda quatro cenários (A1/A2 para `stop_on_first_tool`, B1/B2 para `tool_choice`) com a mesma mensagem dentro de cada par e imprime nº de chamadas ao LLM, ferramentas executadas e `final_output`.

**Nota sobre as evidências:** os testes de [`tests/test_tool_control.py`](tests/test_tool_control.py) usam o `Runner` real do SDK com um modelo simulado (e a API `/classify` simulada), e validam as tabelas acima: 2 vs 1 chamadas ao LLM, `final_output` em JSON, `tool_choice` chegando ao modelo e o reset depois da primeira ferramenta. A transcrição ao vivo com o Groq (`conversa` com saídas reais) ainda não foi gerada, pois exige `GROQ_API_KEY`; o texto exato da resposta do LLM nos cenários A1 e B1 varia entre execuções.

## Testes automatizados

Requer `pytest` e `pytest-asyncio` (`pip install pytest pytest-asyncio`).


Os testes em [`tests/test_agent.py`](tests/test_agent.py) validam o ciclo completo (cache/renovação de JWT, chamada da `@function_tool` contra o endpoint `POST /classify` real via `httpx.ASGITransport` e conversa de 3 turnos no `Runner.run`):

```bash
python -m pytest agent/tests/ -v
```
