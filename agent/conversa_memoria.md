# Demonstração de Memória entre Sessões: Agente SupportDesk (SQLiteSession)

## Sessão 1
`session_id`: `cliente_alice` | itens no histórico ao abrir: 0 | ao fechar: 9

**Cliente:** Oi, sou a Alice. Abri o chamado 3 pedindo o cancelamento de uma compra. Pode ver se ele foi registrado certo?

**Chamadas de ferramenta:**
- `tool_call`: `get_prediction({"query":{"prediction_id":3}})`
- `tool_output`: `{"id": 3, "text": "Preciso cancelar meu pedido", "intent": "Cancellation Request", "confidence": 0.88, "created_at": "2026-10-27 00:12:58"}`

**Agente:** Oi Alice! Sim, o chamado foi registrado corretamente.  
**Detalhes do chamado #3**  
- **Texto original:** Preciso cancelar meu pedido  
- **Intenção classificada:** Cancellation Request  
- **Confiança:** 0,88  
- **Data de abertura:** 27/10/2026  

Como se trata de um pedido de cancelamento, posso te ajudar a confirmar a solicitação, explicar possíveis impactos (como prazo de estorno ou perda de serviços) e, se desejar, avançar com o cancelamento. Você gostaria de prosseguir?

**Cliente:** Isso. O pedido que quero cancelar é o 48213, comprei errado.

**Agente:** Entendi, Alice.  
Você deseja cancelar o pedido número **48213**.  

Para prosseguir com o cancelamento eu precisarei apenas confirmar o pedido e avisar que, normalmente, o estorno é processado em até **7 dias úteis**.  
Há algum motivo específico para o cancelamento ou algo mais que queira nos informar sobre o pedido?  

Por favor, confirme que deseja efetivar o cancelamento e eu iniciarei o processo.

## Sessão 2: retomando a conversa (mesmo session_id)
`session_id`: `cliente_alice` | itens no histórico ao abrir: 9 | ao fechar: 12

**Cliente:** Oi, voltei sobre o cancelamento. Você ainda tem aí o número do pedido que eu te passei?

**Agente:** Sim, Alice! Eu tenho o número **48213** registrado.  

Se quiser prosseguir com o cancelamento, basta confirmar que deseja efetivar a solicitação.

## Sessão com outro session_id
`session_id`: `cliente_novo` | itens no histórico ao abrir: 0 | ao fechar: 6

**Cliente:** Oi, voltei sobre o cancelamento. Você ainda tem aí o número do pedido que eu te passei?

**Chamadas de ferramenta:**
- `tool_call`: `classify_customer_intent({"text":"Oi, voltei sobre o cancelamento. Você ainda tem aí o número do pedido que eu te passei?"})`
- `tool_output`: `{"intent": "Product inquiry", "probability": 0.2334}`

**Agente:** Oi!  
A classificação automática indica baixa confiança em entender exatamente o que você deseja, então eu preciso de uma confirmação rápida.

Você está querendo confirmar o cancelamento do pedido e precisa do número dele? Se possível, poderia me informar o número do pedido que você mencionou? Isso vai nos ajudar a localizar seu caso e prosseguir corretamente.
