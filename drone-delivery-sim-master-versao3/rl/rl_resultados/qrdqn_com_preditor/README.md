# QR-DQN avaliado com o preditor de picos (sinal externo)

## O que foi feito

- O **QR-DQN já tinha sido treinado** antes deste experimento (checkpoint
  `rl/rl_resultados/experimentos/qrdqn/20261023_122550_qrdqn/modelos/qrdqn_seed42.zip`). **Nenhum novo treinamento** foi
  executado e o modelo não foi modificado.
- O preditor de picos (`rl/preditor_picos.py`, baseline estatístico EWMA +
  tendência + percentil 20 do AD) foi executado primeiro e gerou
  `rl/picos_preditos.csv`.
- Cada decisão do QR-DQN foi sincronizada com o sinal de pico de tempo mais
  próximo (±5 min) e comparada ao estado operacional do ambiente.

## O que este resultado NÃO prova

- **Não prova que o QR-DQN aprendeu a usar o preditor.** O agente nunca viu o
  sinal de pico no treino; a observação continua com **11 dimensões** e não foi
  alterada (adicionar uma dimensão quebraria o checkpoint).
- O que esta execução verifica é **coincidência temporal**: se as decisões do
  QR-DQN ocorrem em períodos que o preditor marca como pico e como a frota se
  comporta nesses períodos. Correlação não é aprendizado.
- O cenário é o do ambiente emulado do Gymnasium, com as seeds [1, 2, 3, 4, 5]; os
  números valem para este lote, não como desempenho geral da política.

## Arquivos gerados

| Arquivo | Conteúdo |
|---|---|
| `resultados_qrdqn_preditor.csv` | uma linha por decisão: tempo, AD observado/previsto, limiar, `pico_previsto`, fila, MMT, ação do QR-DQN, frota operacional, drones alugados |
| `resumo_qrdqn_preditor.csv` | resumo por seed + linha agregada (MMT, SLA, fila, frota, aluguel, decisões em/fora de pico, resposta de frota) |
| `grafico_qrdqn_preditor.png` | (1) AD observado × previsto com picos; (2) frota e fila; (3) MMT × SLA |
| `README.md` | este documento |

## Principais números (agregado das 5 seeds)

| Métrica | Valor |
|---|---|
| MMT médio | 43.42 min |
| MMT P95 | 97.59 min |
| SLA (≤ 80 min) | 89.67 % |
| Fila média | 2.05 |
| Frota média | 66.00 |
| Aluguéis de drones | 98.8 por seed / 119.94 drone·h |
| Decisões em pico previsto | 24 |
| Decisões fora de pico previsto | 216 |
| Frota média em pico / fora | 74.03 / 64.98 |
| Fila média em pico / fora | 5.66 / 1.64 |
| Δ frota médio no passo seguinte ao pico previsto | -0.91 drones |
| Δ frota médio em 20 min após pico previsto | -3.28 drones |
| Tempo médio até aumento de frota (episódios de pico) | 10.42 min |
| Episódios de pico com aumento de frota em até 60 min | 3 de 11 |

### Por seed

 Seed  MMT_medio_min  MMT_P95_min  SLA_ok_pct  Fila_media  Frota_media  Decisoes_pico_previsto  Variacao_frota_media_proximo_passo  Tempo_medio_ate_aumento_min
    1          43.37        93.61       89.62        2.42        66.19                      24                               -1.00                         7.50
    2          42.01        96.38       90.10        0.76        65.53                      24                               -0.92                         6.67
    3          44.66       102.26       88.23        3.01        66.16                      24                               -1.00                        16.67
    4          43.21        94.75       90.74        1.91        65.66                      24                               -0.67                        12.50
    5          43.83       100.94       89.66        2.17        66.46                      24                               -0.96                         8.75

## Reprodução

```bash
python3 rl/preditor_picos.py
python3 rl/evaluate_qrdqn_com_preditor.py \
  --algo qrdqn --model rl/modelos/qrdqn_drone_fleet_v2.zip \
  --seeds 1 2 3 4 5 \
  --out-dir rl/rl_resultados/qrdqn_com_preditor
```

Nenhum resultado anterior é apagado: o script escreve apenas dentro de
`rl/rl_resultados/qrdqn_com_preditor/`.

## Notas de leitura

- O primeiro passo de cada seed aparece duas vezes em
  `resultados_qrdqn_preditor.csv`: `reset()` já avança o relógio até o primeiro
  instante de decisão, então a primeira ação é aplicada nesse mesmo instante.
  É comportamento herdado de `evaluate_rl.run_episode` e foi mantido para não
  alterar a lógica do ambiente.
- `pico_previsto` é o sinal do preditor (não depende da seed, pois o ciclo de
  demanda é determinístico); o que varia por seed é o estado operacional.
- Leitura dos números: a frota média é maior em pico previsto
  (74.03 vs 64.98), mas a variação média de
  frota no passo seguinte é -0.91:
  o QR-DQN já opera com frota alta nesses períodos e, na média, enxuga drones
  antes de voltar a crescer (o primeiro aumento ocorre ~
  10.42 min após o início do pico previsto). Isso
  é coerência temporal, não uso consciente do sinal pelo agente.
