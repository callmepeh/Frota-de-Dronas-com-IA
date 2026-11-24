# Preditor de picos de demanda (baseline estatístico)

Este diretório (`rl/`) contém um **preditor simples de picos de demanda** que
usa apenas os logs já produzidos pelo simulador Java. Ele **não é aprendizado
profundo** e não treina nenhum modelo: é um baseline estatístico de previsão,
com três peças auditáveis.

## Como funciona

1. **Leitura dos logs** — `ad_mmt_log_dynamic_run.csv` (Time, CurrentAD,
   MeanMissionTime) e `system_state_log_dynamic_run.csv` (Time, AD, MMT,
   QueueSize, frota). Nomes de coluna são detectados automaticamente
   (`CurrentAD`/`AD`, `MeanMissionTime`/`MMT`), separador `;` e decimal `.`.
2. **Reamostragem em 5 min** — o log de chegadas guarda uma amostra por pedido,
   ruidosa; a mediana por intervalo de 5 min (mesmo `DT_DECISION_INTERVAL` do
   `config.properties`) aproxima o AD médio do período.
2b. **Nível observado** (`AD_nivel_observado`) — mediana centrada de 15 min,
   usada apenas para rotular o pico que realmente ocorreu (retrospectivo).
3. **Suavização EWMA** (`alpha=0.25`) — `AD_suavizado` (esta é causal).
4. **Tendência recente** — inclinação da reta ajustada aos últimos
   `4` pontos suavizados.
5. **Previsão causal de 1 passo (5 min)** — `AD_previsto[t] = EWMA[t-1] +
   tendência[t-1]`; nada do futuro entra no cálculo.
6. **Limiar de pico** — percentil 20 do AD histórico
   (`limiar_pico` ≈ 19525 ms neste lote). **AD menor = intervalo menor
   entre chegadas = maior demanda**, então pico é `AD < limiar`
   (`pico_observado`, `pico_previsto`).

## Arquivos gerados

| Arquivo | Conteúdo |
|---|---|
| `rl/picos_preditos.csv` | `Time(ms)`, `AD_observado`, `AD_nivel_observado`, `AD_suavizado`, `AD_previsto`, `limiar_pico`, `pico_observado`, `pico_previsto`, `QueueSize`, `MMT_minutos` (MMT convertido de ms para minutos) |
| `rl/grafico_predicao_picos.png` | AD observado/suavizado/previsto, linha do limiar, regiões de pico previsto e pontos de pico observado, mais fila e MMT |
| `rl/preditor_picos.py` | o script (com comentários em cada etapa) |
| `rl/README_PREDITOR_PICOS.md` | este documento |

## Números desta execução

- Picos observados: **18** episódios (46 intervalos de 5 min).
- Picos previstos: **11** episódios (24 intervalos de 5 min).
- Acertos (TP): **15** | Falsos alarmes (FP): **9** | Picos perdidos (FN): **31**.
- Precisão: **62.5%** | Recall: **32.6%** | F1: **0.429**.

A previsão é de apenas um passo à frente (5 min), no mesmo ritmo das decisões
do controlador. Ela NÃO promete antecipar o pico com horas de folga; serve
como sinal de curto prazo, barato e explicável.

## Limitações registradas

- O limiar é o percentil 20 do AD de todo o lote analisado (adequado a
  análise offline). Num uso online, recalcule-o sobre uma janela móvel.
- A previsão é uma EWMA com tendência: não modela sazonalidade explícita nem
  mudanças de regime abruptas, e pode atrasar a entrada/saída do pico.
- Métricas de acerto contam **intervalos de 5 min**, não eventos independentes:
  um pico longo gera vários TP.
- O pico observado usa o nível suavizado de 15 min, não o AD bruto de um único
  intervalo: o AD bruto é uma amostra exponencial por pedido e produziria
  "picos" de ruído que nenhuma previsão causal consegue acertar.

## Como o Drones IA pode usar isso para antecipar frota

> Quando o `AD_previsto` cai abaixo do `limiar_pico`, o controlador sabe que a
> taxa de chegada de pedidos vai subir nos próximos minutos. Em vez de reagir
> à fila já formada (o que chega tarde e estoura o SLA de 80 min), o
> dimensionador pode iniciar o aluguel de drones **antes** do pico: o pedido de
> aluguel leva ~15 s de trânsito (`DESLOCAMENTO`) e a missão completa leva
> ~41 min, então ganhar até 5 min de antecedência já reduz fila e MMT.
> O sinal também serve de gatilho de "pré-aquecimento": manter a reserva ociosa
> (`DT_IDLE_RESERVE`) um pouco maior enquanto `pico_previsto=1` e devolver
> alugados quando o AD volta a subir. Como é um sinal externo e barato, ele não
> altera o estado de 11 dimensões do QR-DQN — entra como camada de decisão
> operacional acima do agente, não dentro do modelo.
