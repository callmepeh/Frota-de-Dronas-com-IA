# Relatório — experimento sem Digital Twin

Gerado por `rl/sem_dt/avaliar.py`. Todos os números vêm de simulação a eventos discretos com as mesmas seeds para todas as políticas.

## Protocolo desta execução

- regimes de teste: `estacionario, patamares, markov, choque`;
- seeds de teste: `[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]`;
- regimes de treino do agente: `estacionario, patamares`;
- referência das diferenças pareadas: `DT`;
- reativa sintonizada em `estacionario, patamares` com as seeds `[9001, 9002, 9003]` — nunca nas seeds de teste;
- configuração reativa escolhida: `Reativa(base=55,kf=2.0,fa=0.0,km=2.0,oc=sim)`;
- oráculo de frota fixa: melhor frota **fixa** por regime, escolhida por simulação exaustiva nas próprias seeds de teste (limite superior hindsight).

## 1. Resumo por regime

| Política | Regime | SLA % | SLA crítico % | MMT (min) | P95 (min) | Frota média | Fila média | Aluguel (drone·h) | CPU/decisão (ms) |
|---|---|---|---|---|---|---|---|---|---|
| DT | estacionario | 90.5 | 92.2 | 41.57 | 96.17 | 70.3 | 0.15 | 205.7 | 0.0460 |
| DT | patamares | 90.3 | 93.3 | 41.40 | 96.02 | 73.1 | 0.14 | 261.8 | 0.0460 |
| DT | markov | 90.1 | 91.6 | 41.85 | 97.03 | 73.7 | 0.29 | 274.5 | 0.0450 |
| DT | choque | 90.5 | 91.6 | 41.71 | 95.44 | 73.3 | 0.20 | 265.5 | 0.0460 |
| Agente(dqn_sem_dt_v4_seed42_reward-servico-902e1dd3,v4) | estacionario | 90.0 | 91.8 | 41.88 | 97.25 | 73.5 | 0.17 | 269.8 | 0.2480 |
| Agente(dqn_sem_dt_v4_seed42_reward-servico-902e1dd3,v4) | patamares | 90.3 | 93.5 | 41.52 | 94.77 | 74.7 | 0.09 | 294.1 | 0.2410 |
| Agente(dqn_sem_dt_v4_seed42_reward-servico-902e1dd3,v4) | markov | 90.3 | 91.7 | 41.60 | 95.41 | 77.3 | 0.17 | 345.5 | 0.2410 |
| Agente(dqn_sem_dt_v4_seed42_reward-servico-902e1dd3,v4) | choque | 90.6 | 92.1 | 41.48 | 94.96 | 77.8 | 0.10 | 356.3 | 0.2480 |
| Agente(dqn_sem_dt_v4_seed43_reward-servico-902e1dd3,v4) | estacionario | 89.8 | 91.7 | 42.45 | 95.53 | 68.0 | 1.31 | 159.2 | 0.2380 |
| Agente(dqn_sem_dt_v4_seed43_reward-servico-902e1dd3,v4) | patamares | 90.9 | 93.9 | 41.34 | 94.32 | 71.2 | 0.48 | 223.1 | 0.2510 |
| Agente(dqn_sem_dt_v4_seed43_reward-servico-902e1dd3,v4) | markov | 90.5 | 91.7 | 41.87 | 95.77 | 73.8 | 0.52 | 276.9 | 0.2400 |
| Agente(dqn_sem_dt_v4_seed43_reward-servico-902e1dd3,v4) | choque | 90.7 | 92.0 | 41.86 | 94.86 | 71.1 | 1.11 | 221.8 | 0.2470 |
| Agente(dqn_sem_dt_v4_seed44_reward-servico-902e1dd3,v4) | estacionario | 90.2 | 92.1 | 41.76 | 97.45 | 72.9 | 0.18 | 257.3 | 0.2190 |
| Agente(dqn_sem_dt_v4_seed44_reward-servico-902e1dd3,v4) | patamares | 90.1 | 93.2 | 41.74 | 95.57 | 74.7 | 0.28 | 294.5 | 0.2110 |
| Agente(dqn_sem_dt_v4_seed44_reward-servico-902e1dd3,v4) | markov | 90.5 | 91.9 | 41.68 | 95.70 | 76.5 | 0.33 | 329.4 | 0.2070 |
| Agente(dqn_sem_dt_v4_seed44_reward-servico-902e1dd3,v4) | choque | 90.3 | 91.9 | 41.58 | 95.50 | 76.9 | 0.29 | 337.3 | 0.2410 |
| Agente(dqn_sem_dt_v4_seed45_reward-servico-902e1dd3,v4) | estacionario | 90.4 | 92.1 | 41.34 | 95.23 | 72.2 | 0.11 | 244.0 | 0.2300 |
| Agente(dqn_sem_dt_v4_seed45_reward-servico-902e1dd3,v4) | patamares | 90.7 | 93.5 | 41.36 | 94.07 | 73.2 | 0.25 | 264.6 | 0.2350 |
| Agente(dqn_sem_dt_v4_seed45_reward-servico-902e1dd3,v4) | markov | 90.7 | 92.4 | 41.55 | 95.13 | 76.5 | 0.22 | 330.9 | 0.2390 |
| Agente(dqn_sem_dt_v4_seed45_reward-servico-902e1dd3,v4) | choque | 90.6 | 91.9 | 41.44 | 94.58 | 76.5 | 0.07 | 330.5 | 0.2230 |
| Agente(dqn_sem_dt_v4_seed46_reward-servico-902e1dd3,v4) | estacionario | 90.0 | 91.9 | 41.47 | 96.17 | 74.0 | 0.09 | 279.5 | 0.2230 |
| Agente(dqn_sem_dt_v4_seed46_reward-servico-902e1dd3,v4) | patamares | 90.6 | 93.4 | 41.49 | 95.20 | 77.4 | 0.07 | 347.8 | 0.2240 |
| Agente(dqn_sem_dt_v4_seed46_reward-servico-902e1dd3,v4) | markov | 90.5 | 91.9 | 41.54 | 96.56 | 77.5 | 0.12 | 349.8 | 0.2490 |
| Agente(dqn_sem_dt_v4_seed46_reward-servico-902e1dd3,v4) | choque | 90.5 | 92.0 | 41.49 | 94.55 | 77.9 | 0.04 | 357.1 | 0.2310 |
| Agente(qrdqn_sem_dt_v4_seed42_reward-servico-902e1dd3,v4) | estacionario | 90.5 | 92.3 | 41.51 | 95.79 | 71.3 | 0.17 | 225.3 | 0.2790 |
| Agente(qrdqn_sem_dt_v4_seed42_reward-servico-902e1dd3,v4) | patamares | 90.4 | 93.5 | 41.50 | 95.35 | 77.2 | 0.13 | 343.3 | 0.2660 |
| Agente(qrdqn_sem_dt_v4_seed42_reward-servico-902e1dd3,v4) | markov | 89.9 | 91.3 | 42.05 | 97.50 | 76.7 | 0.44 | 334.7 | 0.2650 |
| Agente(qrdqn_sem_dt_v4_seed42_reward-servico-902e1dd3,v4) | choque | 90.4 | 91.9 | 41.43 | 95.00 | 76.6 | 0.05 | 331.5 | 0.2650 |
| Agente(qrdqn_sem_dt_v4_seed43_reward-servico-902e1dd3,v4) | estacionario | 90.5 | 92.0 | 41.58 | 95.73 | 71.1 | 0.20 | 222.4 | 0.2650 |
| Agente(qrdqn_sem_dt_v4_seed43_reward-servico-902e1dd3,v4) | patamares | 90.4 | 93.0 | 42.19 | 95.86 | 72.7 | 1.16 | 254.8 | 0.3050 |
| Agente(qrdqn_sem_dt_v4_seed43_reward-servico-902e1dd3,v4) | markov | 90.2 | 91.8 | 41.66 | 96.83 | 74.2 | 0.71 | 283.6 | 0.2940 |
| Agente(qrdqn_sem_dt_v4_seed43_reward-servico-902e1dd3,v4) | choque | 90.6 | 91.8 | 41.71 | 94.83 | 75.2 | 0.23 | 305.0 | 0.3010 |
| Agente(qrdqn_sem_dt_v4_seed44_reward-servico-902e1dd3,v4) | estacionario | 90.2 | 92.0 | 41.73 | 96.03 | 70.9 | 0.36 | 217.7 | 0.3030 |
| Agente(qrdqn_sem_dt_v4_seed44_reward-servico-902e1dd3,v4) | patamares | 89.7 | 92.6 | 42.71 | 97.54 | 71.6 | 1.57 | 231.7 | 0.3130 |
| Agente(qrdqn_sem_dt_v4_seed44_reward-servico-902e1dd3,v4) | markov | 90.2 | 91.9 | 42.17 | 95.49 | 73.2 | 1.11 | 264.4 | 0.3090 |
| Agente(qrdqn_sem_dt_v4_seed44_reward-servico-902e1dd3,v4) | choque | 90.3 | 91.9 | 41.88 | 95.73 | 73.5 | 0.63 | 269.1 | 0.3070 |
| Agente(qrdqn_sem_dt_v4_seed45_reward-servico-902e1dd3,v4) | estacionario | 90.2 | 92.0 | 41.57 | 96.02 | 72.1 | 0.08 | 242.9 | 0.3110 |
| Agente(qrdqn_sem_dt_v4_seed45_reward-servico-902e1dd3,v4) | patamares | 90.8 | 93.7 | 41.40 | 93.91 | 73.2 | 0.51 | 263.5 | 0.3250 |
| Agente(qrdqn_sem_dt_v4_seed45_reward-servico-902e1dd3,v4) | markov | 90.3 | 91.7 | 41.74 | 95.98 | 76.1 | 0.34 | 321.4 | 0.3320 |
| Agente(qrdqn_sem_dt_v4_seed45_reward-servico-902e1dd3,v4) | choque | 90.4 | 91.9 | 41.64 | 95.89 | 75.9 | 0.09 | 318.8 | 0.3050 |
| Agente(qrdqn_sem_dt_v4_seed46_reward-servico-902e1dd3,v4) | estacionario | 90.3 | 92.2 | 41.44 | 95.83 | 72.7 | 0.05 | 254.7 | 0.2750 |
| Agente(qrdqn_sem_dt_v4_seed46_reward-servico-902e1dd3,v4) | patamares | 90.4 | 93.4 | 41.42 | 95.09 | 73.8 | 0.41 | 276.7 | 0.2790 |
| Agente(qrdqn_sem_dt_v4_seed46_reward-servico-902e1dd3,v4) | markov | 90.4 | 91.9 | 41.65 | 95.28 | 76.2 | 0.35 | 324.3 | 0.2880 |
| Agente(qrdqn_sem_dt_v4_seed46_reward-servico-902e1dd3,v4) | choque | 90.4 | 91.8 | 41.53 | 94.83 | 76.9 | 0.05 | 338.3 | 0.2890 |

## 2. Resumo geral (todos os regimes)

| Política | SLA % | MMT (min) | P95 (min) | Frota média | Fila média | Aluguel (drone·h) |
|---|---|---|---|---|---|---|
| DT | 90.3 | 41.63 | 96.17 | 72.6 | 0.20 | 251.9 |
| Agente(dqn_sem_dt_v4_seed42_reward-servico-902e1dd3,v4) | 90.3 | 41.62 | 95.60 | 75.8 | 0.13 | 316.4 |
| Agente(dqn_sem_dt_v4_seed43_reward-servico-902e1dd3,v4) | 90.5 | 41.88 | 95.12 | 71.0 | 0.85 | 220.3 |
| Agente(dqn_sem_dt_v4_seed44_reward-servico-902e1dd3,v4) | 90.3 | 41.69 | 96.05 | 75.2 | 0.27 | 304.6 |
| Agente(dqn_sem_dt_v4_seed45_reward-servico-902e1dd3,v4) | 90.6 | 41.42 | 94.75 | 74.6 | 0.16 | 292.5 |
| Agente(dqn_sem_dt_v4_seed46_reward-servico-902e1dd3,v4) | 90.4 | 41.50 | 95.62 | 76.7 | 0.08 | 333.5 |
| Agente(qrdqn_sem_dt_v4_seed42_reward-servico-902e1dd3,v4) | 90.3 | 41.62 | 95.91 | 75.4 | 0.20 | 308.7 |
| Agente(qrdqn_sem_dt_v4_seed43_reward-servico-902e1dd3,v4) | 90.4 | 41.78 | 95.81 | 73.3 | 0.57 | 266.5 |
| Agente(qrdqn_sem_dt_v4_seed44_reward-servico-902e1dd3,v4) | 90.1 | 42.12 | 96.19 | 72.3 | 0.92 | 245.7 |
| Agente(qrdqn_sem_dt_v4_seed45_reward-servico-902e1dd3,v4) | 90.4 | 41.59 | 95.45 | 74.3 | 0.26 | 286.6 |
| Agente(qrdqn_sem_dt_v4_seed46_reward-servico-902e1dd3,v4) | 90.4 | 41.51 | 95.25 | 74.9 | 0.22 | 298.5 |

## 3. Degradação ao mudar de regime

| Política | SLA estacionario | SLA patamares | SLA markov | SLA choque | ΔSLA estacionario | ΔSLA patamares | ΔSLA markov | ΔSLA choque | Amplitude (p.p.) |
|---|---|---|---|---|---|---|---|---|---|
| Agente(qrdqn_sem_dt_v4_seed46_reward-servico-902e1dd3,v4) | 90.3 | 90.4 | 90.4 | 90.4 | +0.0 | +0.1 | +0.1 | +0.1 | 0.12 |
| Agente(dqn_sem_dt_v4_seed45_reward-servico-902e1dd3,v4) | 90.4 | 90.7 | 90.7 | 90.6 | +0.0 | +0.3 | +0.3 | +0.2 | 0.31 |
| Agente(qrdqn_sem_dt_v4_seed43_reward-servico-902e1dd3,v4) | 90.5 | 90.4 | 90.2 | 90.6 | +0.0 | -0.1 | -0.2 | +0.1 | 0.32 |
| DT | 90.5 | 90.3 | 90.1 | 90.5 | +0.0 | -0.2 | -0.4 | -0.1 | 0.38 |
| Agente(dqn_sem_dt_v4_seed44_reward-servico-902e1dd3,v4) | 90.2 | 90.1 | 90.5 | 90.3 | +0.0 | -0.1 | +0.3 | +0.1 | 0.45 |
| Agente(qrdqn_sem_dt_v4_seed42_reward-servico-902e1dd3,v4) | 90.5 | 90.4 | 89.9 | 90.4 | +0.0 | -0.2 | -0.6 | -0.2 | 0.61 |
| Agente(qrdqn_sem_dt_v4_seed45_reward-servico-902e1dd3,v4) | 90.2 | 90.8 | 90.3 | 90.4 | +0.0 | +0.6 | +0.1 | +0.2 | 0.61 |
| Agente(qrdqn_sem_dt_v4_seed44_reward-servico-902e1dd3,v4) | 90.2 | 89.7 | 90.2 | 90.3 | +0.0 | -0.6 | -0.0 | +0.1 | 0.62 |
| Agente(dqn_sem_dt_v4_seed46_reward-servico-902e1dd3,v4) | 90.0 | 90.6 | 90.5 | 90.5 | +0.0 | +0.6 | +0.5 | +0.5 | 0.63 |
| Agente(dqn_sem_dt_v4_seed42_reward-servico-902e1dd3,v4) | 90.0 | 90.3 | 90.3 | 90.6 | +0.0 | +0.3 | +0.3 | +0.6 | 0.64 |
| Agente(dqn_sem_dt_v4_seed43_reward-servico-902e1dd3,v4) | 89.8 | 90.9 | 90.5 | 90.7 | +0.0 | +1.1 | +0.7 | +0.8 | 1.06 |

A coluna **amplitude** é `máx − mín` do SLA entre os regimes: é a medida direta de robustez à mudança de regime, independente de qual regime é o melhor.

ΔSLA é a diferença em pontos percentuais frente ao regime `estacionario` (o único que o DT assume). Leitura: um controlador que depende de um modelo de demanda específico perde serviço quando o regime muda; um controlador sem modelo não tem o que perder.

## 4. Diferenças pareadas frente a `DT`

| Regime | Política | ΔSLA (p.p.) | IC95 | ΔMMT (min) | IC95 | Δfrota | IC95 | ΔSLA crítico |
|---|---|---|---|---|---|---|---|---|
| choque | Agente(dqn_sem_dt_v4_seed42_reward-servico-902e1dd3,v4) | +0.18 | 0.53 | -0.23 | 0.62 | +4.54 | 0.59 | +0.50 |
| estacionario | Agente(dqn_sem_dt_v4_seed42_reward-servico-902e1dd3,v4) | -0.53 | 0.66 | +0.31 | 0.73 | +3.21 | 0.59 | -0.37 |
| markov | Agente(dqn_sem_dt_v4_seed42_reward-servico-902e1dd3,v4) | +0.11 | 0.51 | -0.25 | 0.44 | +3.54 | 0.59 | +0.15 |
| patamares | Agente(dqn_sem_dt_v4_seed42_reward-servico-902e1dd3,v4) | +0.03 | 0.86 | +0.12 | 0.81 | +1.61 | 0.62 | +0.16 |
| TODOS | Agente(dqn_sem_dt_v4_seed42_reward-servico-902e1dd3,v4) | -0.05 | 0.30 | -0.01 | 0.30 | +3.23 | 0.43 | +0.11 |
| choque | Agente(dqn_sem_dt_v4_seed43_reward-servico-902e1dd3,v4) | +0.21 | 0.66 | +0.14 | 0.69 | -2.19 | 0.80 | +0.43 |
| estacionario | Agente(dqn_sem_dt_v4_seed43_reward-servico-902e1dd3,v4) | -0.71 | 0.54 | +0.89 | 0.65 | -2.32 | 0.87 | -0.45 |
| markov | Agente(dqn_sem_dt_v4_seed43_reward-servico-902e1dd3,v4) | +0.34 | 0.45 | +0.02 | 0.56 | +0.12 | 0.32 | +0.08 |
| patamares | Agente(dqn_sem_dt_v4_seed43_reward-servico-902e1dd3,v4) | +0.60 | 0.64 | -0.06 | 0.59 | -1.94 | 0.73 | +0.56 |
| TODOS | Agente(dqn_sem_dt_v4_seed43_reward-servico-902e1dd3,v4) | +0.11 | 0.30 | +0.25 | 0.29 | -1.58 | 0.44 | +0.15 |
| choque | Agente(dqn_sem_dt_v4_seed44_reward-servico-902e1dd3,v4) | -0.12 | 0.61 | -0.14 | 0.77 | +3.59 | 0.53 | +0.28 |
| estacionario | Agente(dqn_sem_dt_v4_seed44_reward-servico-902e1dd3,v4) | -0.32 | 0.57 | +0.19 | 0.59 | +2.58 | 0.42 | -0.14 |
| markov | Agente(dqn_sem_dt_v4_seed44_reward-servico-902e1dd3,v4) | +0.39 | 0.56 | -0.17 | 0.59 | +2.74 | 0.41 | +0.28 |
| patamares | Agente(dqn_sem_dt_v4_seed44_reward-servico-902e1dd3,v4) | -0.19 | 0.81 | +0.34 | 0.79 | +1.63 | 0.62 | -0.10 |
| TODOS | Agente(dqn_sem_dt_v4_seed44_reward-servico-902e1dd3,v4) | -0.06 | 0.29 | +0.05 | 0.30 | +2.64 | 0.31 | +0.08 |
| choque | Agente(dqn_sem_dt_v4_seed45_reward-servico-902e1dd3,v4) | +0.19 | 0.54 | -0.28 | 0.40 | +3.25 | 0.58 | +0.33 |
| estacionario | Agente(dqn_sem_dt_v4_seed45_reward-servico-902e1dd3,v4) | -0.11 | 0.62 | -0.23 | 0.52 | +1.92 | 0.32 | -0.09 |
| markov | Agente(dqn_sem_dt_v4_seed45_reward-servico-902e1dd3,v4) | +0.53 | 0.70 | -0.30 | 0.64 | +2.82 | 0.47 | +0.80 |
| patamares | Agente(dqn_sem_dt_v4_seed45_reward-servico-902e1dd3,v4) | +0.45 | 0.54 | -0.04 | 0.50 | +0.14 | 0.71 | +0.20 |
| TODOS | Agente(dqn_sem_dt_v4_seed45_reward-servico-902e1dd3,v4) | +0.27 | 0.27 | -0.21 | 0.23 | +2.03 | 0.45 | +0.31 |
| choque | Agente(dqn_sem_dt_v4_seed46_reward-servico-902e1dd3,v4) | -0.00 | 0.39 | -0.22 | 0.46 | +4.58 | 0.68 | +0.39 |
| estacionario | Agente(dqn_sem_dt_v4_seed46_reward-servico-902e1dd3,v4) | -0.52 | 0.87 | -0.10 | 0.66 | +3.69 | 0.51 | -0.28 |
| markov | Agente(dqn_sem_dt_v4_seed46_reward-servico-902e1dd3,v4) | +0.39 | 0.80 | -0.31 | 0.70 | +3.76 | 0.60 | +0.31 |
| patamares | Agente(dqn_sem_dt_v4_seed46_reward-servico-902e1dd3,v4) | +0.36 | 0.78 | +0.09 | 0.77 | +4.30 | 0.68 | +0.05 |
| TODOS | Agente(dqn_sem_dt_v4_seed46_reward-servico-902e1dd3,v4) | +0.06 | 0.34 | -0.13 | 0.29 | +4.08 | 0.29 | +0.12 |
| choque | Agente(qrdqn_sem_dt_v4_seed42_reward-servico-902e1dd3,v4) | -0.09 | 0.65 | -0.29 | 0.69 | +3.30 | 0.67 | +0.30 |
| estacionario | Agente(qrdqn_sem_dt_v4_seed42_reward-servico-902e1dd3,v4) | +0.02 | 0.50 | -0.06 | 0.63 | +0.98 | 0.63 | +0.07 |
| markov | Agente(qrdqn_sem_dt_v4_seed42_reward-servico-902e1dd3,v4) | -0.21 | 0.35 | +0.20 | 0.44 | +3.01 | 0.75 | -0.29 |
| patamares | Agente(qrdqn_sem_dt_v4_seed42_reward-servico-902e1dd3,v4) | +0.12 | 0.77 | +0.10 | 0.47 | +4.07 | 1.15 | +0.17 |
| TODOS | Agente(qrdqn_sem_dt_v4_seed42_reward-servico-902e1dd3,v4) | -0.04 | 0.26 | -0.01 | 0.25 | +2.84 | 0.51 | +0.06 |
| choque | Agente(qrdqn_sem_dt_v4_seed43_reward-servico-902e1dd3,v4) | +0.12 | 0.57 | -0.00 | 0.66 | +1.97 | 0.56 | +0.25 |
| estacionario | Agente(qrdqn_sem_dt_v4_seed43_reward-servico-902e1dd3,v4) | -0.05 | 0.79 | +0.01 | 0.84 | +0.84 | 0.50 | -0.19 |
| markov | Agente(qrdqn_sem_dt_v4_seed43_reward-servico-902e1dd3,v4) | +0.11 | 0.53 | -0.19 | 0.74 | +0.46 | 0.59 | +0.20 |
| patamares | Agente(qrdqn_sem_dt_v4_seed43_reward-servico-902e1dd3,v4) | +0.14 | 0.95 | +0.79 | 0.74 | -0.35 | 0.78 | -0.35 |
| TODOS | Agente(qrdqn_sem_dt_v4_seed43_reward-servico-902e1dd3,v4) | +0.08 | 0.32 | +0.15 | 0.34 | +0.73 | 0.38 | -0.02 |
| choque | Agente(qrdqn_sem_dt_v4_seed44_reward-servico-902e1dd3,v4) | -0.16 | 0.84 | +0.16 | 0.74 | +0.18 | 0.66 | +0.29 |
| estacionario | Agente(qrdqn_sem_dt_v4_seed44_reward-servico-902e1dd3,v4) | -0.30 | 0.42 | +0.16 | 0.54 | +0.60 | 0.55 | -0.19 |
| markov | Agente(qrdqn_sem_dt_v4_seed44_reward-servico-902e1dd3,v4) | +0.04 | 0.76 | +0.32 | 0.68 | -0.51 | 0.66 | +0.27 |
| patamares | Agente(qrdqn_sem_dt_v4_seed44_reward-servico-902e1dd3,v4) | -0.60 | 0.78 | +1.31 | 0.84 | -1.51 | 0.73 | -0.77 |
| TODOS | Agente(qrdqn_sem_dt_v4_seed44_reward-servico-902e1dd3,v4) | -0.26 | 0.32 | +0.49 | 0.34 | -0.31 | 0.38 | -0.10 |
| choque | Agente(qrdqn_sem_dt_v4_seed45_reward-servico-902e1dd3,v4) | -0.08 | 0.53 | -0.07 | 0.68 | +2.66 | 0.62 | +0.33 |
| estacionario | Agente(qrdqn_sem_dt_v4_seed45_reward-servico-902e1dd3,v4) | -0.33 | 0.60 | +0.00 | 0.56 | +1.86 | 0.47 | -0.23 |
| markov | Agente(qrdqn_sem_dt_v4_seed45_reward-servico-902e1dd3,v4) | +0.17 | 0.46 | -0.11 | 0.54 | +2.35 | 0.75 | +0.11 |
| patamares | Agente(qrdqn_sem_dt_v4_seed45_reward-servico-902e1dd3,v4) | +0.53 | 0.68 | -0.00 | 0.71 | +0.08 | 0.77 | +0.35 |
| TODOS | Agente(qrdqn_sem_dt_v4_seed45_reward-servico-902e1dd3,v4) | +0.07 | 0.27 | -0.05 | 0.27 | +1.74 | 0.43 | +0.14 |
| choque | Agente(qrdqn_sem_dt_v4_seed46_reward-servico-902e1dd3,v4) | -0.02 | 0.38 | -0.18 | 0.49 | +3.64 | 0.73 | +0.21 |
| estacionario | Agente(qrdqn_sem_dt_v4_seed46_reward-servico-902e1dd3,v4) | -0.22 | 0.43 | -0.12 | 0.53 | +2.45 | 0.49 | +0.02 |
| markov | Agente(qrdqn_sem_dt_v4_seed46_reward-servico-902e1dd3,v4) | +0.25 | 0.54 | -0.20 | 0.57 | +2.49 | 0.78 | +0.32 |
| patamares | Agente(qrdqn_sem_dt_v4_seed46_reward-servico-902e1dd3,v4) | +0.15 | 0.82 | +0.03 | 0.72 | +0.75 | 1.11 | +0.07 |
| TODOS | Agente(qrdqn_sem_dt_v4_seed46_reward-servico-902e1dd3,v4) | +0.04 | 0.25 | -0.12 | 0.25 | +2.33 | 0.48 | +0.15 |

Δ > 0 em SLA significa melhor serviço; Δ > 0 em MMT/frota/fila significa pior. O IC é a 95% sobre as diferenças por (regime, seed).

## 5. Oráculo de frota fixa (limite hindsight)

| Regime | Frota | SLA % | MMT (min) | Critério |
|---|---|---|---|---|
| estacionario | 90 | 90.2 | 41.80 | menor frota com SLA >= meta |
| patamares | 85 | 90.2 | 42.40 | menor frota com SLA >= meta |
| markov | 95 | 90.4 | 41.61 | menor frota com SLA >= meta |
| choque | 90 | 90.1 | 42.04 | menor frota com SLA >= meta |

## 6. Regret frente ao oráculo

| Política | Regime | Frota oráculo | Δfrota | ΔSLA vs oráculo (p.p.) | ΔMMT vs oráculo (min) |
|---|---|---|---|---|---|
| DT | estacionario | 90 | -19.7 | -0.3 | -0.2 |
| DT | patamares | 85 | -11.9 | -0.1 | -1.0 |
| DT | markov | 95 | -21.3 | +0.2 | +0.2 |
| DT | choque | 90 | -16.7 | -0.3 | -0.3 |
| Agente(dqn_sem_dt_v4_seed42_reward-servico-902e1dd3,v4) | estacionario | 90 | -16.5 | +0.2 | +0.1 |
| Agente(dqn_sem_dt_v4_seed42_reward-servico-902e1dd3,v4) | patamares | 85 | -10.3 | -0.1 | -0.9 |
| Agente(dqn_sem_dt_v4_seed42_reward-servico-902e1dd3,v4) | markov | 95 | -17.7 | +0.1 | -0.0 |
| Agente(dqn_sem_dt_v4_seed42_reward-servico-902e1dd3,v4) | choque | 90 | -12.2 | -0.5 | -0.6 |
| Agente(dqn_sem_dt_v4_seed43_reward-servico-902e1dd3,v4) | estacionario | 90 | -22.0 | +0.4 | +0.7 |
| Agente(dqn_sem_dt_v4_seed43_reward-servico-902e1dd3,v4) | patamares | 85 | -13.8 | -0.7 | -1.1 |
| Agente(dqn_sem_dt_v4_seed43_reward-servico-902e1dd3,v4) | markov | 95 | -21.2 | -0.1 | +0.3 |
| Agente(dqn_sem_dt_v4_seed43_reward-servico-902e1dd3,v4) | choque | 90 | -18.9 | -0.6 | -0.2 |
| Agente(dqn_sem_dt_v4_seed44_reward-servico-902e1dd3,v4) | estacionario | 90 | -17.1 | +0.0 | -0.0 |
| Agente(dqn_sem_dt_v4_seed44_reward-servico-902e1dd3,v4) | patamares | 85 | -10.3 | +0.1 | -0.7 |
| Agente(dqn_sem_dt_v4_seed44_reward-servico-902e1dd3,v4) | markov | 95 | -18.5 | -0.1 | +0.1 |
| Agente(dqn_sem_dt_v4_seed44_reward-servico-902e1dd3,v4) | choque | 90 | -13.1 | -0.2 | -0.5 |
| Agente(dqn_sem_dt_v4_seed45_reward-servico-902e1dd3,v4) | estacionario | 90 | -17.8 | -0.2 | -0.5 |
| Agente(dqn_sem_dt_v4_seed45_reward-servico-902e1dd3,v4) | patamares | 85 | -11.8 | -0.6 | -1.0 |
| Agente(dqn_sem_dt_v4_seed45_reward-servico-902e1dd3,v4) | markov | 95 | -18.4 | -0.3 | -0.1 |
| Agente(dqn_sem_dt_v4_seed45_reward-servico-902e1dd3,v4) | choque | 90 | -13.5 | -0.5 | -0.6 |
| Agente(dqn_sem_dt_v4_seed46_reward-servico-902e1dd3,v4) | estacionario | 90 | -16.0 | +0.2 | -0.3 |
| Agente(dqn_sem_dt_v4_seed46_reward-servico-902e1dd3,v4) | patamares | 85 | -7.6 | -0.5 | -0.9 |
| Agente(dqn_sem_dt_v4_seed46_reward-servico-902e1dd3,v4) | markov | 95 | -17.5 | -0.1 | -0.1 |
| Agente(dqn_sem_dt_v4_seed46_reward-servico-902e1dd3,v4) | choque | 90 | -12.1 | -0.3 | -0.6 |
| Agente(qrdqn_sem_dt_v4_seed42_reward-servico-902e1dd3,v4) | estacionario | 90 | -18.7 | -0.3 | -0.3 |
| Agente(qrdqn_sem_dt_v4_seed42_reward-servico-902e1dd3,v4) | patamares | 85 | -7.8 | -0.2 | -0.9 |
| Agente(qrdqn_sem_dt_v4_seed42_reward-servico-902e1dd3,v4) | markov | 95 | -18.3 | +0.5 | +0.4 |
| Agente(qrdqn_sem_dt_v4_seed42_reward-servico-902e1dd3,v4) | choque | 90 | -13.4 | -0.3 | -0.6 |
| Agente(qrdqn_sem_dt_v4_seed43_reward-servico-902e1dd3,v4) | estacionario | 90 | -18.9 | -0.3 | -0.2 |
| Agente(qrdqn_sem_dt_v4_seed43_reward-servico-902e1dd3,v4) | patamares | 85 | -12.3 | -0.2 | -0.2 |
| Agente(qrdqn_sem_dt_v4_seed43_reward-servico-902e1dd3,v4) | markov | 95 | -20.8 | +0.1 | +0.1 |
| Agente(qrdqn_sem_dt_v4_seed43_reward-servico-902e1dd3,v4) | choque | 90 | -14.8 | -0.5 | -0.3 |
| Agente(qrdqn_sem_dt_v4_seed44_reward-servico-902e1dd3,v4) | estacionario | 90 | -19.1 | -0.0 | -0.1 |
| Agente(qrdqn_sem_dt_v4_seed44_reward-servico-902e1dd3,v4) | patamares | 85 | -13.4 | +0.5 | +0.3 |
| Agente(qrdqn_sem_dt_v4_seed44_reward-servico-902e1dd3,v4) | markov | 95 | -21.8 | +0.2 | +0.6 |
| Agente(qrdqn_sem_dt_v4_seed44_reward-servico-902e1dd3,v4) | choque | 90 | -16.5 | -0.2 | -0.2 |
| Agente(qrdqn_sem_dt_v4_seed45_reward-servico-902e1dd3,v4) | estacionario | 90 | -17.9 | +0.0 | -0.2 |
| Agente(qrdqn_sem_dt_v4_seed45_reward-servico-902e1dd3,v4) | patamares | 85 | -11.8 | -0.6 | -1.0 |
| Agente(qrdqn_sem_dt_v4_seed45_reward-servico-902e1dd3,v4) | markov | 95 | -18.9 | +0.1 | +0.1 |
| Agente(qrdqn_sem_dt_v4_seed45_reward-servico-902e1dd3,v4) | choque | 90 | -14.1 | -0.3 | -0.4 |
| Agente(qrdqn_sem_dt_v4_seed46_reward-servico-902e1dd3,v4) | estacionario | 90 | -17.3 | -0.1 | -0.3 |
| Agente(qrdqn_sem_dt_v4_seed46_reward-servico-902e1dd3,v4) | patamares | 85 | -11.2 | -0.3 | -1.0 |
| Agente(qrdqn_sem_dt_v4_seed46_reward-servico-902e1dd3,v4) | markov | 95 | -18.8 | +0.0 | +0.0 |
| Agente(qrdqn_sem_dt_v4_seed46_reward-servico-902e1dd3,v4) | choque | 90 | -13.1 | -0.3 | -0.5 |

Δ positivo = pior que o oráculo. Δfrota negativo significa usar menos drones que a frota fixa necessária para 90% de SLA — o que só é uma vantagem quando o ΔSLA correspondente está perto de zero.

## 7. Leitura automática

- **Robustez à mudança de regime**: menor amplitude de SLA = Agente(qrdqn_sem_dt_v4_seed46_reward-servico-902e1dd3,v4) (0.12 p.p.); maior = Agente(dqn_sem_dt_v4_seed43_reward-servico-902e1dd3,v4) (1.06 p.p.).
- Um controlador com a mesma estrutura de controle mas com o modelo de demanda errado aparece com amplitude alta; com o modelo certo, amplitude baixa. Se os dois aparecem juntos na tabela (ex.: `DT@50min` e `DT_informado@50min`), a diferença entre eles é o valor do modelo.
- **choque** (não visto no treino): melhor SLA = Agente(dqn_sem_dt_v4_seed43_reward-servico-902e1dd3,v4) (90.7%). Entre as que atingem SLA ≥ 90%, a menor frota média é Agente(dqn_sem_dt_v4_seed43_reward-servico-902e1dd3,v4) (71.1 drones, SLA 90.7%).
- **estacionario** (visto no treino): melhor SLA = Agente(qrdqn_sem_dt_v4_seed42_reward-servico-902e1dd3,v4) (90.5%). Entre as que atingem SLA ≥ 90%, a menor frota média é DT (70.3 drones, SLA 90.5%).
- **markov** (não visto no treino): melhor SLA = Agente(dqn_sem_dt_v4_seed45_reward-servico-902e1dd3,v4) (90.7%). Entre as que atingem SLA ≥ 90%, a menor frota média é Agente(qrdqn_sem_dt_v4_seed44_reward-servico-902e1dd3,v4) (73.2 drones, SLA 90.2%).
- **patamares** (visto no treino): melhor SLA = Agente(dqn_sem_dt_v4_seed43_reward-servico-902e1dd3,v4) (90.9%). Entre as que atingem SLA ≥ 90%, a menor frota média é Agente(dqn_sem_dt_v4_seed43_reward-servico-902e1dd3,v4) (71.2 drones, SLA 90.9%).
- **Agente(dqn_sem_dt_v4_seed42_reward-servico-902e1dd3,v4) vs DT** (todos os regimes): ΔSLA = -0.05 p.p. [IC +0.30], ΔMMT = -0.01 min [IC +0.30], Δfrota = +3.23 [IC +0.43].
- **Agente(dqn_sem_dt_v4_seed43_reward-servico-902e1dd3,v4) vs DT** (todos os regimes): ΔSLA = +0.11 p.p. [IC +0.30], ΔMMT = +0.25 min [IC +0.29], Δfrota = -1.58 [IC +0.44].
- **Agente(dqn_sem_dt_v4_seed44_reward-servico-902e1dd3,v4) vs DT** (todos os regimes): ΔSLA = -0.06 p.p. [IC +0.29], ΔMMT = +0.05 min [IC +0.30], Δfrota = +2.64 [IC +0.31].
- **Agente(dqn_sem_dt_v4_seed45_reward-servico-902e1dd3,v4) vs DT** (todos os regimes): ΔSLA = +0.27 p.p. [IC +0.27], ΔMMT = -0.21 min [IC +0.23], Δfrota = +2.03 [IC +0.45].
- **Agente(dqn_sem_dt_v4_seed46_reward-servico-902e1dd3,v4) vs DT** (todos os regimes): ΔSLA = +0.06 p.p. [IC +0.34], ΔMMT = -0.13 min [IC +0.29], Δfrota = +4.08 [IC +0.29].
- **Agente(qrdqn_sem_dt_v4_seed42_reward-servico-902e1dd3,v4) vs DT** (todos os regimes): ΔSLA = -0.04 p.p. [IC +0.26], ΔMMT = -0.01 min [IC +0.25], Δfrota = +2.84 [IC +0.51].
- **Agente(qrdqn_sem_dt_v4_seed43_reward-servico-902e1dd3,v4) vs DT** (todos os regimes): ΔSLA = +0.08 p.p. [IC +0.32], ΔMMT = +0.15 min [IC +0.34], Δfrota = +0.73 [IC +0.38].
- **Agente(qrdqn_sem_dt_v4_seed44_reward-servico-902e1dd3,v4) vs DT** (todos os regimes): ΔSLA = -0.26 p.p. [IC +0.32], ΔMMT = +0.49 min [IC +0.34], Δfrota = -0.31 [IC +0.38].
- **Agente(qrdqn_sem_dt_v4_seed45_reward-servico-902e1dd3,v4) vs DT** (todos os regimes): ΔSLA = +0.07 p.p. [IC +0.27], ΔMMT = -0.05 min [IC +0.27], Δfrota = +1.74 [IC +0.43].
- **Agente(qrdqn_sem_dt_v4_seed46_reward-servico-902e1dd3,v4) vs DT** (todos os regimes): ΔSLA = +0.04 p.p. [IC +0.25], ΔMMT = -0.12 min [IC +0.25], Δfrota = +2.33 [IC +0.48].
- **DT / estacionario**: serviço a -0.3 p.p. de SLA e -0.2 min de MMT do oráculo de frota fixa (90 drones), usando 19.7 drones a menos.
- **DT / patamares**: serviço a -0.1 p.p. de SLA e -1.0 min de MMT do oráculo de frota fixa (85 drones), usando 11.9 drones a menos.
- **DT / markov**: serviço a +0.2 p.p. de SLA e +0.2 min de MMT do oráculo de frota fixa (95 drones), usando 21.3 drones a menos.
- **DT / choque**: serviço a -0.3 p.p. de SLA e -0.3 min de MMT do oráculo de frota fixa (90 drones), usando 16.7 drones a menos.
- **Agente(dqn_sem_dt_v4_seed42_reward-servico-902e1dd3,v4) / estacionario**: serviço a +0.2 p.p. de SLA e +0.1 min de MMT do oráculo de frota fixa (90 drones), usando 16.5 drones a menos.
- **Agente(dqn_sem_dt_v4_seed42_reward-servico-902e1dd3,v4) / patamares**: serviço a -0.1 p.p. de SLA e -0.9 min de MMT do oráculo de frota fixa (85 drones), usando 10.3 drones a menos.
- **Agente(dqn_sem_dt_v4_seed42_reward-servico-902e1dd3,v4) / markov**: serviço a +0.1 p.p. de SLA e -0.0 min de MMT do oráculo de frota fixa (95 drones), usando 17.7 drones a menos.
- **Agente(dqn_sem_dt_v4_seed42_reward-servico-902e1dd3,v4) / choque**: serviço a -0.5 p.p. de SLA e -0.6 min de MMT do oráculo de frota fixa (90 drones), usando 12.2 drones a menos.
- **Agente(dqn_sem_dt_v4_seed43_reward-servico-902e1dd3,v4) / estacionario**: serviço a +0.4 p.p. de SLA e +0.7 min de MMT do oráculo de frota fixa (90 drones), usando 22.0 drones a menos.
- **Agente(dqn_sem_dt_v4_seed43_reward-servico-902e1dd3,v4) / patamares**: serviço a -0.7 p.p. de SLA e -1.1 min de MMT do oráculo de frota fixa (85 drones), usando 13.8 drones a menos.
- **Agente(dqn_sem_dt_v4_seed43_reward-servico-902e1dd3,v4) / markov**: serviço a -0.1 p.p. de SLA e +0.3 min de MMT do oráculo de frota fixa (95 drones), usando 21.2 drones a menos.
- **Agente(dqn_sem_dt_v4_seed43_reward-servico-902e1dd3,v4) / choque**: serviço a -0.6 p.p. de SLA e -0.2 min de MMT do oráculo de frota fixa (90 drones), usando 18.9 drones a menos.
- **Agente(dqn_sem_dt_v4_seed44_reward-servico-902e1dd3,v4) / estacionario**: serviço a +0.0 p.p. de SLA e -0.0 min de MMT do oráculo de frota fixa (90 drones), usando 17.1 drones a menos.
- **Agente(dqn_sem_dt_v4_seed44_reward-servico-902e1dd3,v4) / patamares**: serviço a +0.1 p.p. de SLA e -0.7 min de MMT do oráculo de frota fixa (85 drones), usando 10.3 drones a menos.
- **Agente(dqn_sem_dt_v4_seed44_reward-servico-902e1dd3,v4) / markov**: serviço a -0.1 p.p. de SLA e +0.1 min de MMT do oráculo de frota fixa (95 drones), usando 18.5 drones a menos.
- **Agente(dqn_sem_dt_v4_seed44_reward-servico-902e1dd3,v4) / choque**: serviço a -0.2 p.p. de SLA e -0.5 min de MMT do oráculo de frota fixa (90 drones), usando 13.1 drones a menos.
- **Agente(dqn_sem_dt_v4_seed45_reward-servico-902e1dd3,v4) / estacionario**: serviço a -0.2 p.p. de SLA e -0.5 min de MMT do oráculo de frota fixa (90 drones), usando 17.8 drones a menos.
- **Agente(dqn_sem_dt_v4_seed45_reward-servico-902e1dd3,v4) / patamares**: serviço a -0.6 p.p. de SLA e -1.0 min de MMT do oráculo de frota fixa (85 drones), usando 11.8 drones a menos.
- **Agente(dqn_sem_dt_v4_seed45_reward-servico-902e1dd3,v4) / markov**: serviço a -0.3 p.p. de SLA e -0.1 min de MMT do oráculo de frota fixa (95 drones), usando 18.4 drones a menos.
- **Agente(dqn_sem_dt_v4_seed45_reward-servico-902e1dd3,v4) / choque**: serviço a -0.5 p.p. de SLA e -0.6 min de MMT do oráculo de frota fixa (90 drones), usando 13.5 drones a menos.
- **Agente(dqn_sem_dt_v4_seed46_reward-servico-902e1dd3,v4) / estacionario**: serviço a +0.2 p.p. de SLA e -0.3 min de MMT do oráculo de frota fixa (90 drones), usando 16.0 drones a menos.
- **Agente(dqn_sem_dt_v4_seed46_reward-servico-902e1dd3,v4) / patamares**: serviço a -0.5 p.p. de SLA e -0.9 min de MMT do oráculo de frota fixa (85 drones), usando 7.6 drones a menos.
- **Agente(dqn_sem_dt_v4_seed46_reward-servico-902e1dd3,v4) / markov**: serviço a -0.1 p.p. de SLA e -0.1 min de MMT do oráculo de frota fixa (95 drones), usando 17.5 drones a menos.
- **Agente(dqn_sem_dt_v4_seed46_reward-servico-902e1dd3,v4) / choque**: serviço a -0.3 p.p. de SLA e -0.6 min de MMT do oráculo de frota fixa (90 drones), usando 12.1 drones a menos.
- **Agente(qrdqn_sem_dt_v4_seed42_reward-servico-902e1dd3,v4) / estacionario**: serviço a -0.3 p.p. de SLA e -0.3 min de MMT do oráculo de frota fixa (90 drones), usando 18.7 drones a menos.
- **Agente(qrdqn_sem_dt_v4_seed42_reward-servico-902e1dd3,v4) / patamares**: serviço a -0.2 p.p. de SLA e -0.9 min de MMT do oráculo de frota fixa (85 drones), usando 7.8 drones a menos.
- **Agente(qrdqn_sem_dt_v4_seed42_reward-servico-902e1dd3,v4) / markov**: serviço a +0.5 p.p. de SLA e +0.4 min de MMT do oráculo de frota fixa (95 drones), usando 18.3 drones a menos.
- **Agente(qrdqn_sem_dt_v4_seed42_reward-servico-902e1dd3,v4) / choque**: serviço a -0.3 p.p. de SLA e -0.6 min de MMT do oráculo de frota fixa (90 drones), usando 13.4 drones a menos.
- **Agente(qrdqn_sem_dt_v4_seed43_reward-servico-902e1dd3,v4) / estacionario**: serviço a -0.3 p.p. de SLA e -0.2 min de MMT do oráculo de frota fixa (90 drones), usando 18.9 drones a menos.
- **Agente(qrdqn_sem_dt_v4_seed43_reward-servico-902e1dd3,v4) / patamares**: serviço a -0.2 p.p. de SLA e -0.2 min de MMT do oráculo de frota fixa (85 drones), usando 12.3 drones a menos.
- **Agente(qrdqn_sem_dt_v4_seed43_reward-servico-902e1dd3,v4) / markov**: serviço a +0.1 p.p. de SLA e +0.1 min de MMT do oráculo de frota fixa (95 drones), usando 20.8 drones a menos.
- **Agente(qrdqn_sem_dt_v4_seed43_reward-servico-902e1dd3,v4) / choque**: serviço a -0.5 p.p. de SLA e -0.3 min de MMT do oráculo de frota fixa (90 drones), usando 14.8 drones a menos.
- **Agente(qrdqn_sem_dt_v4_seed44_reward-servico-902e1dd3,v4) / estacionario**: serviço a -0.0 p.p. de SLA e -0.1 min de MMT do oráculo de frota fixa (90 drones), usando 19.1 drones a menos.
- **Agente(qrdqn_sem_dt_v4_seed44_reward-servico-902e1dd3,v4) / patamares**: serviço a +0.5 p.p. de SLA e +0.3 min de MMT do oráculo de frota fixa (85 drones), usando 13.4 drones a menos.
- **Agente(qrdqn_sem_dt_v4_seed44_reward-servico-902e1dd3,v4) / markov**: serviço a +0.2 p.p. de SLA e +0.6 min de MMT do oráculo de frota fixa (95 drones), usando 21.8 drones a menos.
- **Agente(qrdqn_sem_dt_v4_seed44_reward-servico-902e1dd3,v4) / choque**: serviço a -0.2 p.p. de SLA e -0.2 min de MMT do oráculo de frota fixa (90 drones), usando 16.5 drones a menos.
- **Agente(qrdqn_sem_dt_v4_seed45_reward-servico-902e1dd3,v4) / estacionario**: serviço a +0.0 p.p. de SLA e -0.2 min de MMT do oráculo de frota fixa (90 drones), usando 17.9 drones a menos.
- **Agente(qrdqn_sem_dt_v4_seed45_reward-servico-902e1dd3,v4) / patamares**: serviço a -0.6 p.p. de SLA e -1.0 min de MMT do oráculo de frota fixa (85 drones), usando 11.8 drones a menos.
- **Agente(qrdqn_sem_dt_v4_seed45_reward-servico-902e1dd3,v4) / markov**: serviço a +0.1 p.p. de SLA e +0.1 min de MMT do oráculo de frota fixa (95 drones), usando 18.9 drones a menos.
- **Agente(qrdqn_sem_dt_v4_seed45_reward-servico-902e1dd3,v4) / choque**: serviço a -0.3 p.p. de SLA e -0.4 min de MMT do oráculo de frota fixa (90 drones), usando 14.1 drones a menos.
- **Agente(qrdqn_sem_dt_v4_seed46_reward-servico-902e1dd3,v4) / estacionario**: serviço a -0.1 p.p. de SLA e -0.3 min de MMT do oráculo de frota fixa (90 drones), usando 17.3 drones a menos.
- **Agente(qrdqn_sem_dt_v4_seed46_reward-servico-902e1dd3,v4) / patamares**: serviço a -0.3 p.p. de SLA e -1.0 min de MMT do oráculo de frota fixa (85 drones), usando 11.2 drones a menos.
- **Agente(qrdqn_sem_dt_v4_seed46_reward-servico-902e1dd3,v4) / markov**: serviço a +0.0 p.p. de SLA e +0.0 min de MMT do oráculo de frota fixa (95 drones), usando 18.8 drones a menos.
- **Agente(qrdqn_sem_dt_v4_seed46_reward-servico-902e1dd3,v4) / choque**: serviço a -0.3 p.p. de SLA e -0.5 min de MMT do oráculo de frota fixa (90 drones), usando 13.1 drones a menos.

## 8. Como reproduzir

```bash
cd rl
python3 sem_dt/treinar.py --obs-version v4 --timesteps 200000 --seeds 42 43
python3 sem_dt/avaliar.py \
  --regimes estacionario patamares markov choque \
  --seeds 1 2 3 4 5 6 7 8 9 10 \
  --politicas dt agente:sem_dt/modelos/rodadas/servico/dqn/dqn_sem_dt_v4_seed42_reward-servico-902e1dd3.zip:v4:dqn agente:sem_dt/modelos/rodadas/servico/dqn/dqn_sem_dt_v4_seed43_reward-servico-902e1dd3.zip:v4:dqn agente:sem_dt/modelos/rodadas/servico/dqn/dqn_sem_dt_v4_seed44_reward-servico-902e1dd3.zip:v4:dqn agente:sem_dt/modelos/rodadas/servico/dqn/dqn_sem_dt_v4_seed45_reward-servico-902e1dd3.zip:v4:dqn agente:sem_dt/modelos/rodadas/servico/dqn/dqn_sem_dt_v4_seed46_reward-servico-902e1dd3.zip:v4:dqn agente:sem_dt/modelos/rodadas/servico/qrdqn/qrdqn_sem_dt_v4_seed42_reward-servico-902e1dd3.zip:v4:qrdqn agente:sem_dt/modelos/rodadas/servico/qrdqn/qrdqn_sem_dt_v4_seed43_reward-servico-902e1dd3.zip:v4:qrdqn agente:sem_dt/modelos/rodadas/servico/qrdqn/qrdqn_sem_dt_v4_seed44_reward-servico-902e1dd3.zip:v4:qrdqn agente:sem_dt/modelos/rodadas/servico/qrdqn/qrdqn_sem_dt_v4_seed45_reward-servico-902e1dd3.zip:v4:qrdqn agente:sem_dt/modelos/rodadas/servico/qrdqn/qrdqn_sem_dt_v4_seed46_reward-servico-902e1dd3.zip:v4:qrdqn
```

> Limitações: a emulação é validada contra os CSVs do simulador Java, mas as conclusões valem primeiro para este ambiente; os regimes `markov`/`choque` são sintéticos e documentados em `regimes.py`; o oráculo hindsight é otimista por construção.
