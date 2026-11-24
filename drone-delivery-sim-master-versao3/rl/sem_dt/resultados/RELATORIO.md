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
| Estatico60 | estacionario | 66.9 | 82.6 | 66.53 | 134.97 | 60.0 | 29.11 | 0.0 | 0.0000 |
| Estatico60 | patamares | 71.5 | 88.8 | 63.09 | 126.61 | 60.0 | 26.75 | 0.0 | 0.0000 |
| Estatico60 | markov | 52.2 | 51.7 | 85.20 | 172.94 | 60.0 | 63.81 | 0.0 | 0.0000 |
| Estatico60 | choque | 37.1 | 43.4 | 100.01 | 181.16 | 60.0 | 75.01 | 0.0 | 0.0000 |
| Reativa | estacionario | 89.8 | 91.7 | 43.14 | 97.54 | 66.9 | 2.27 | 138.8 | 0.0030 |
| Reativa | patamares | 89.6 | 92.9 | 43.17 | 96.99 | 68.5 | 2.76 | 170.5 | 0.0030 |
| Reativa | markov | 89.7 | 90.9 | 43.33 | 98.33 | 69.8 | 2.65 | 196.1 | 0.0030 |
| Reativa | choque | 89.6 | 91.0 | 43.35 | 97.32 | 69.4 | 2.64 | 188.8 | 0.0030 |
| DT | estacionario | 90.5 | 92.2 | 41.57 | 96.17 | 70.3 | 0.15 | 205.7 | 0.0390 |
| DT | patamares | 90.3 | 93.3 | 41.40 | 96.02 | 73.1 | 0.14 | 261.8 | 0.0380 |
| DT | markov | 90.1 | 91.6 | 41.85 | 97.03 | 73.7 | 0.29 | 274.5 | 0.0380 |
| DT | choque | 90.5 | 91.6 | 41.71 | 95.44 | 73.3 | 0.20 | 265.5 | 0.0370 |
| DT@50min | estacionario | 89.0 | 91.7 | 43.90 | 100.37 | 66.4 | 3.00 | 128.7 | 0.0190 |
| DT@50min | patamares | 78.0 | 91.0 | 56.85 | 118.76 | 62.6 | 18.99 | 52.6 | 0.0190 |
| DT@50min | markov | 70.7 | 76.9 | 64.15 | 129.10 | 64.6 | 30.65 | 92.0 | 0.0190 |
| DT@50min | choque | 82.3 | 86.8 | 51.60 | 112.41 | 66.5 | 13.24 | 130.4 | 0.0200 |
| DT_informado@50min | estacionario | 89.0 | 91.7 | 43.90 | 100.37 | 66.4 | 3.00 | 128.7 | 0.0190 |
| DT_informado@50min | patamares | 89.4 | 93.0 | 43.04 | 97.90 | 69.2 | 2.03 | 183.3 | 0.0200 |
| DT_informado@50min | markov | 88.4 | 89.4 | 45.31 | 101.29 | 69.9 | 4.64 | 197.9 | 0.0220 |
| DT_informado@50min | choque | 89.4 | 91.3 | 44.08 | 97.79 | 68.6 | 4.09 | 171.2 | 0.0200 |
| Agente(dqn_sem_dt_v4_seed42,v4) | estacionario | 89.9 | 91.7 | 42.40 | 96.76 | 67.7 | 1.26 | 154.5 | 0.2980 |
| Agente(dqn_sem_dt_v4_seed42,v4) | patamares | 89.3 | 92.5 | 43.34 | 98.58 | 69.3 | 2.30 | 186.2 | 0.2210 |
| Agente(dqn_sem_dt_v4_seed42,v4) | markov | 90.0 | 91.9 | 42.49 | 96.41 | 70.8 | 1.65 | 215.5 | 0.2030 |
| Agente(dqn_sem_dt_v4_seed42,v4) | choque | 90.4 | 91.9 | 42.18 | 94.65 | 70.4 | 1.26 | 208.7 | 0.1990 |
| Agente(dqn_sem_dt_v4_seed43,v4) | estacionario | 90.1 | 91.9 | 42.31 | 96.46 | 67.0 | 1.16 | 140.4 | 0.2090 |
| Agente(dqn_sem_dt_v4_seed43,v4) | patamares | 90.6 | 93.5 | 41.86 | 95.55 | 69.7 | 0.79 | 193.9 | 0.1920 |
| Agente(dqn_sem_dt_v4_seed43,v4) | markov | 89.8 | 91.3 | 42.05 | 96.75 | 72.9 | 0.60 | 257.9 | 0.2030 |
| Agente(dqn_sem_dt_v4_seed43,v4) | choque | 90.7 | 92.4 | 42.05 | 94.82 | 69.7 | 1.18 | 194.3 | 0.2110 |
| Agente(dqn_sem_dt_v3_seed42,v3) | estacionario | 89.6 | 91.1 | 42.99 | 98.15 | 67.3 | 1.88 | 145.8 | 0.1910 |
| Agente(dqn_sem_dt_v3_seed42,v3) | patamares | 89.2 | 91.9 | 44.55 | 97.84 | 68.8 | 4.21 | 175.8 | 0.1970 |
| Agente(dqn_sem_dt_v3_seed42,v3) | markov | 90.1 | 91.7 | 42.73 | 96.34 | 69.7 | 2.21 | 194.7 | 0.1960 |
| Agente(dqn_sem_dt_v3_seed42,v3) | choque | 90.1 | 91.3 | 42.82 | 96.22 | 69.3 | 1.99 | 186.4 | 0.2040 |
| Agente(dqn_sem_dt_v2_seed42,v2) | estacionario | 89.8 | 91.3 | 42.67 | 97.39 | 67.9 | 1.58 | 157.9 | 0.1650 |
| Agente(dqn_sem_dt_v2_seed42,v2) | patamares | 89.3 | 92.7 | 43.80 | 98.33 | 69.5 | 2.98 | 190.1 | 0.1670 |
| Agente(dqn_sem_dt_v2_seed42,v2) | markov | 89.6 | 90.4 | 43.25 | 97.43 | 71.0 | 2.82 | 219.8 | 0.1660 |
| Agente(dqn_sem_dt_v2_seed42,v2) | choque | 90.0 | 91.5 | 42.55 | 96.60 | 70.6 | 1.40 | 212.8 | 0.1630 |

## 2. Resumo geral (todos os regimes)

| Política | SLA % | MMT (min) | P95 (min) | Frota média | Fila média | Aluguel (drone·h) |
|---|---|---|---|---|---|---|
| Estatico60 | 56.9 | 78.71 | 153.92 | 60.0 | 48.67 | 0.0 |
| Reativa | 89.7 | 43.25 | 97.55 | 68.7 | 2.58 | 173.6 |
| DT | 90.3 | 41.63 | 96.17 | 72.6 | 0.20 | 251.9 |
| DT@50min | 80.0 | 54.13 | 115.16 | 65.0 | 16.47 | 100.9 |
| DT_informado@50min | 89.1 | 44.08 | 99.34 | 68.5 | 3.44 | 170.3 |
| Agente(dqn_sem_dt_v4_seed42,v4) | 89.9 | 42.60 | 96.60 | 69.6 | 1.62 | 191.2 |
| Agente(dqn_sem_dt_v4_seed43,v4) | 90.3 | 42.07 | 95.89 | 69.8 | 0.93 | 196.6 |
| Agente(dqn_sem_dt_v3_seed42,v3) | 89.7 | 43.27 | 97.14 | 68.8 | 2.57 | 175.7 |
| Agente(dqn_sem_dt_v2_seed42,v2) | 89.6 | 43.07 | 97.44 | 69.8 | 2.20 | 195.1 |

## 3. Degradação ao mudar de regime

| Política | SLA estacionario | SLA patamares | SLA markov | SLA choque | ΔSLA estacionario | ΔSLA patamares | ΔSLA markov | ΔSLA choque | Amplitude (p.p.) |
|---|---|---|---|---|---|---|---|---|---|
| Reativa | 89.8 | 89.6 | 89.7 | 89.6 | +0.0 | -0.2 | -0.1 | -0.2 | 0.20 |
| DT | 90.5 | 90.3 | 90.1 | 90.5 | +0.0 | -0.2 | -0.4 | -0.1 | 0.38 |
| Agente(dqn_sem_dt_v2_seed42,v2) | 89.8 | 89.3 | 89.6 | 90.0 | +0.0 | -0.5 | -0.2 | +0.2 | 0.75 |
| Agente(dqn_sem_dt_v4_seed43,v4) | 90.1 | 90.6 | 89.8 | 90.7 | +0.0 | +0.4 | -0.3 | +0.6 | 0.86 |
| Agente(dqn_sem_dt_v3_seed42,v3) | 89.6 | 89.2 | 90.1 | 90.1 | +0.0 | -0.4 | +0.5 | +0.5 | 0.88 |
| DT_informado@50min | 89.0 | 89.4 | 88.4 | 89.4 | +0.0 | +0.3 | -0.6 | +0.4 | 1.03 |
| Agente(dqn_sem_dt_v4_seed42,v4) | 89.9 | 89.3 | 90.0 | 90.4 | +0.0 | -0.6 | +0.0 | +0.5 | 1.12 |
| DT@50min | 89.0 | 78.0 | 70.7 | 82.3 | +0.0 | -11.0 | -18.3 | -6.7 | 18.34 |
| Estatico60 | 66.9 | 71.5 | 52.2 | 37.1 | +0.0 | +4.7 | -14.6 | -29.7 | 34.40 |

A coluna **amplitude** é `máx − mín` do SLA entre os regimes: é a medida direta de robustez à mudança de regime, independente de qual regime é o melhor.

ΔSLA é a diferença em pontos percentuais frente ao regime `estacionario` (o único que o DT assume). Leitura: um controlador que depende de um modelo de demanda específico perde serviço quando o regime muda; um controlador sem modelo não tem o que perder.

## 4. Diferenças pareadas frente a `DT`

| Regime | Política | ΔSLA (p.p.) | IC95 | ΔMMT (min) | IC95 | Δfrota | IC95 | ΔSLA crítico |
|---|---|---|---|---|---|---|---|---|
| choque | Agente(dqn_sem_dt_v2_seed42,v2) | -0.44 | 0.52 | +0.84 | 0.61 | -2.64 | 0.72 | -0.09 |
| estacionario | Agente(dqn_sem_dt_v2_seed42,v2) | -0.76 | 0.68 | +1.11 | 0.76 | -2.38 | 0.53 | -0.90 |
| markov | Agente(dqn_sem_dt_v2_seed42,v2) | -0.59 | 0.64 | +1.40 | 0.70 | -2.74 | 0.62 | -1.16 |
| patamares | Agente(dqn_sem_dt_v2_seed42,v2) | -1.01 | 1.03 | +2.41 | 0.80 | -3.59 | 0.71 | -0.60 |
| TODOS | Agente(dqn_sem_dt_v2_seed42,v2) | -0.70 | 0.33 | +1.44 | 0.36 | -2.84 | 0.32 | -0.69 |
| choque | Agente(dqn_sem_dt_v3_seed42,v3) | -0.40 | 0.59 | +1.11 | 0.70 | -3.96 | 0.71 | -0.26 |
| estacionario | Agente(dqn_sem_dt_v3_seed42,v3) | -0.94 | 0.90 | +1.42 | 0.88 | -2.99 | 0.58 | -1.05 |
| markov | Agente(dqn_sem_dt_v3_seed42,v3) | -0.05 | 0.59 | +0.88 | 0.54 | -3.99 | 0.69 | +0.10 |
| patamares | Agente(dqn_sem_dt_v3_seed42,v3) | -1.06 | 0.84 | +3.15 | 0.64 | -4.30 | 0.69 | -1.47 |
| TODOS | Agente(dqn_sem_dt_v3_seed42,v3) | -0.61 | 0.34 | +1.64 | 0.42 | -3.81 | 0.33 | -0.67 |
| choque | Agente(dqn_sem_dt_v4_seed42,v4) | -0.02 | 0.65 | +0.47 | 0.63 | -2.84 | 0.72 | +0.30 |
| estacionario | Agente(dqn_sem_dt_v4_seed42,v4) | -0.58 | 0.83 | +0.83 | 0.70 | -2.56 | 0.44 | -0.45 |
| markov | Agente(dqn_sem_dt_v4_seed42,v4) | -0.16 | 0.69 | +0.64 | 0.47 | -2.96 | 0.54 | +0.27 |
| patamares | Agente(dqn_sem_dt_v4_seed42,v4) | -0.96 | 0.92 | +1.94 | 0.74 | -3.78 | 1.00 | -0.81 |
| TODOS | Agente(dqn_sem_dt_v4_seed42,v4) | -0.43 | 0.36 | +0.97 | 0.33 | -3.03 | 0.34 | -0.17 |
| choque | Agente(dqn_sem_dt_v4_seed43,v4) | +0.25 | 0.59 | +0.34 | 0.35 | -3.56 | 0.42 | +0.81 |
| estacionario | Agente(dqn_sem_dt_v4_seed43,v4) | -0.41 | 0.56 | +0.75 | 0.69 | -3.26 | 0.74 | -0.29 |
| markov | Agente(dqn_sem_dt_v4_seed43,v4) | -0.30 | 0.67 | +0.20 | 0.74 | -0.83 | 0.66 | -0.33 |
| patamares | Agente(dqn_sem_dt_v4_seed43,v4) | +0.28 | 0.63 | +0.46 | 0.67 | -3.40 | 0.76 | +0.15 |
| TODOS | Agente(dqn_sem_dt_v4_seed43,v4) | -0.04 | 0.28 | +0.43 | 0.28 | -2.76 | 0.46 | +0.09 |
| choque | DT@50min | -8.14 | 4.62 | +9.89 | 4.78 | -6.76 | 0.58 | -4.75 |
| estacionario | DT@50min | -1.50 | 1.60 | +2.33 | 1.93 | -3.85 | 0.29 | -0.53 |
| markov | DT@50min | -19.46 | 5.98 | +22.30 | 5.76 | -9.13 | 0.59 | -14.73 |
| patamares | DT@50min | -12.25 | 2.79 | +15.46 | 2.32 | -10.46 | 0.78 | -2.36 |
| TODOS | DT@50min | -10.34 | 2.75 | +12.49 | 2.94 | -7.55 | 0.85 | -5.59 |
| choque | DT_informado@50min | -1.01 | 1.32 | +2.37 | 2.10 | -4.72 | 0.40 | -0.31 |
| estacionario | DT_informado@50min | -1.50 | 1.60 | +2.33 | 1.93 | -3.85 | 0.29 | -0.53 |
| markov | DT_informado@50min | -1.73 | 1.51 | +3.46 | 2.34 | -3.83 | 0.52 | -2.18 |
| patamares | DT_informado@50min | -0.91 | 0.63 | +1.64 | 0.65 | -3.93 | 0.40 | -0.29 |
| TODOS | DT_informado@50min | -1.29 | 0.58 | +2.45 | 0.83 | -4.08 | 0.21 | -0.83 |
| choque | Estatico60 | -53.34 | 6.91 | +58.30 | 10.67 | -13.28 | 0.71 | -48.23 |
| estacionario | Estatico60 | -23.67 | 5.34 | +24.96 | 4.89 | -10.28 | 0.38 | -9.60 |
| markov | Estatico60 | -37.92 | 3.00 | +43.35 | 4.63 | -13.73 | 0.54 | -39.90 |
| patamares | Estatico60 | -18.77 | 3.05 | +21.69 | 2.18 | -13.09 | 0.71 | -4.53 |
| TODOS | Estatico60 | -33.42 | 4.84 | +37.08 | 5.52 | -12.59 | 0.51 | -25.57 |
| choque | Reativa | -0.82 | 0.65 | +1.64 | 0.66 | -3.83 | 0.79 | -0.56 |
| estacionario | Reativa | -0.71 | 0.74 | +1.57 | 0.70 | -3.34 | 0.43 | -0.51 |
| markov | Reativa | -0.44 | 0.66 | +1.48 | 0.56 | -3.92 | 0.65 | -0.65 |
| patamares | Reativa | -0.66 | 0.75 | +1.77 | 0.55 | -4.57 | 0.54 | -0.46 |
| TODOS | Reativa | -0.66 | 0.30 | +1.62 | 0.27 | -3.92 | 0.30 | -0.55 |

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
| Estatico60 | estacionario | 90 | -30.0 | +23.4 | +24.7 |
| Estatico60 | patamares | 85 | -25.0 | +18.7 | +20.7 |
| Estatico60 | markov | 95 | -35.0 | +38.2 | +43.6 |
| Estatico60 | choque | 90 | -30.0 | +53.0 | +58.0 |
| Reativa | estacionario | 90 | -23.1 | +0.4 | +1.4 |
| Reativa | patamares | 85 | -16.5 | +0.6 | +0.8 |
| Reativa | markov | 95 | -25.2 | +0.7 | +1.7 |
| Reativa | choque | 90 | -20.6 | +0.5 | +1.3 |
| DT | estacionario | 90 | -19.7 | -0.3 | -0.2 |
| DT | patamares | 85 | -11.9 | -0.1 | -1.0 |
| DT | markov | 95 | -21.3 | +0.2 | +0.2 |
| DT | choque | 90 | -16.7 | -0.3 | -0.3 |
| DT@50min | estacionario | 90 | -23.6 | +1.2 | +2.1 |
| DT@50min | patamares | 85 | -22.4 | +12.2 | +14.5 |
| DT@50min | markov | 95 | -30.4 | +19.7 | +22.5 |
| DT@50min | choque | 90 | -23.5 | +7.8 | +9.6 |
| DT_informado@50min | estacionario | 90 | -23.6 | +1.2 | +2.1 |
| DT_informado@50min | patamares | 85 | -15.8 | +0.8 | +0.6 |
| DT_informado@50min | markov | 95 | -25.1 | +2.0 | +3.7 |
| DT_informado@50min | choque | 90 | -21.4 | +0.7 | +2.0 |
| Agente(dqn_sem_dt_v4_seed42,v4) | estacionario | 90 | -22.3 | +0.3 | +0.6 |
| Agente(dqn_sem_dt_v4_seed42,v4) | patamares | 85 | -15.7 | +0.9 | +0.9 |
| Agente(dqn_sem_dt_v4_seed42,v4) | markov | 95 | -24.2 | +0.4 | +0.9 |
| Agente(dqn_sem_dt_v4_seed42,v4) | choque | 90 | -19.6 | -0.3 | +0.1 |
| Agente(dqn_sem_dt_v4_seed43,v4) | estacionario | 90 | -23.0 | +0.1 | +0.5 |
| Agente(dqn_sem_dt_v4_seed43,v4) | patamares | 85 | -15.3 | -0.4 | -0.5 |
| Agente(dqn_sem_dt_v4_seed43,v4) | markov | 95 | -22.1 | +0.6 | +0.4 |
| Agente(dqn_sem_dt_v4_seed43,v4) | choque | 90 | -20.3 | -0.6 | +0.0 |
| Agente(dqn_sem_dt_v3_seed42,v3) | estacionario | 90 | -22.7 | +0.6 | +1.2 |
| Agente(dqn_sem_dt_v3_seed42,v3) | patamares | 85 | -16.2 | +1.0 | +2.1 |
| Agente(dqn_sem_dt_v3_seed42,v3) | markov | 95 | -25.3 | +0.3 | +1.1 |
| Agente(dqn_sem_dt_v3_seed42,v3) | choque | 90 | -20.7 | +0.1 | +0.8 |
| Agente(dqn_sem_dt_v2_seed42,v2) | estacionario | 90 | -22.1 | +0.5 | +0.9 |
| Agente(dqn_sem_dt_v2_seed42,v2) | patamares | 85 | -15.5 | +0.9 | +1.4 |
| Agente(dqn_sem_dt_v2_seed42,v2) | markov | 95 | -24.0 | +0.8 | +1.6 |
| Agente(dqn_sem_dt_v2_seed42,v2) | choque | 90 | -19.4 | +0.1 | +0.5 |

Δ positivo = pior que o oráculo. Δfrota negativo significa usar menos drones que a frota fixa necessária para 90% de SLA — o que só é uma vantagem quando o ΔSLA correspondente está perto de zero.

## 7. Leitura automática

- **Robustez à mudança de regime**: menor amplitude de SLA = Reativa (0.20 p.p.); maior = Estatico60 (34.40 p.p.).
- Um controlador com a mesma estrutura de controle mas com o modelo de demanda errado aparece com amplitude alta; com o modelo certo, amplitude baixa. Se os dois aparecem juntos na tabela (ex.: `DT@50min` e `DT_informado@50min`), a diferença entre eles é o valor do modelo.
- **choque** (não visto no treino): melhor SLA = Agente(dqn_sem_dt_v4_seed43,v4) (90.7%). Entre as que atingem SLA ≥ 90%, a menor frota média é Agente(dqn_sem_dt_v3_seed42,v3) (69.3 drones, SLA 90.1%).
- **estacionario** (visto no treino): melhor SLA = DT (90.5%). Entre as que atingem SLA ≥ 90%, a menor frota média é Agente(dqn_sem_dt_v4_seed43,v4) (67.0 drones, SLA 90.1%).
- **markov** (não visto no treino): melhor SLA = DT (90.1%). Entre as que atingem SLA ≥ 90%, a menor frota média é Agente(dqn_sem_dt_v3_seed42,v3) (69.7 drones, SLA 90.1%).
- **patamares** (visto no treino): melhor SLA = Agente(dqn_sem_dt_v4_seed43,v4) (90.6%). Entre as que atingem SLA ≥ 90%, a menor frota média é Agente(dqn_sem_dt_v4_seed43,v4) (69.7 drones, SLA 90.6%).
- **Agente(dqn_sem_dt_v2_seed42,v2) vs DT** (todos os regimes): ΔSLA = -0.70 p.p. [IC +0.33], ΔMMT = +1.44 min [IC +0.36], Δfrota = -2.84 [IC +0.32].
- **Agente(dqn_sem_dt_v3_seed42,v3) vs DT** (todos os regimes): ΔSLA = -0.61 p.p. [IC +0.34], ΔMMT = +1.64 min [IC +0.42], Δfrota = -3.81 [IC +0.33].
- **Agente(dqn_sem_dt_v4_seed42,v4) vs DT** (todos os regimes): ΔSLA = -0.43 p.p. [IC +0.36], ΔMMT = +0.97 min [IC +0.33], Δfrota = -3.03 [IC +0.34].
- **Agente(dqn_sem_dt_v4_seed43,v4) vs DT** (todos os regimes): ΔSLA = -0.04 p.p. [IC +0.28], ΔMMT = +0.43 min [IC +0.28], Δfrota = -2.76 [IC +0.46].
- **DT@50min vs DT** (todos os regimes): ΔSLA = -10.34 p.p. [IC +2.75], ΔMMT = +12.49 min [IC +2.94], Δfrota = -7.55 [IC +0.85].
- **DT_informado@50min vs DT** (todos os regimes): ΔSLA = -1.29 p.p. [IC +0.58], ΔMMT = +2.45 min [IC +0.83], Δfrota = -4.08 [IC +0.21].
- **Estatico60 vs DT** (todos os regimes): ΔSLA = -33.42 p.p. [IC +4.84], ΔMMT = +37.08 min [IC +5.52], Δfrota = -12.59 [IC +0.51].
- **Reativa vs DT** (todos os regimes): ΔSLA = -0.66 p.p. [IC +0.30], ΔMMT = +1.62 min [IC +0.27], Δfrota = -3.92 [IC +0.30].
- **Estatico60 / estacionario**: perde +23.4 p.p. de SLA e +24.7 min de MMT frente ao oráculo de frota fixa (90 drones).
- **Estatico60 / patamares**: perde +18.7 p.p. de SLA e +20.7 min de MMT frente ao oráculo de frota fixa (85 drones).
- **Estatico60 / markov**: perde +38.2 p.p. de SLA e +43.6 min de MMT frente ao oráculo de frota fixa (95 drones).
- **Estatico60 / choque**: perde +53.0 p.p. de SLA e +58.0 min de MMT frente ao oráculo de frota fixa (90 drones).
- **Reativa / estacionario**: serviço a +0.4 p.p. de SLA e +1.4 min de MMT do oráculo de frota fixa (90 drones), usando 23.1 drones a menos.
- **Reativa / patamares**: serviço a +0.6 p.p. de SLA e +0.8 min de MMT do oráculo de frota fixa (85 drones), usando 16.5 drones a menos.
- **Reativa / markov**: serviço a +0.7 p.p. de SLA e +1.7 min de MMT do oráculo de frota fixa (95 drones), usando 25.2 drones a menos.
- **Reativa / choque**: serviço a +0.5 p.p. de SLA e +1.3 min de MMT do oráculo de frota fixa (90 drones), usando 20.6 drones a menos.
- **DT / estacionario**: serviço a -0.3 p.p. de SLA e -0.2 min de MMT do oráculo de frota fixa (90 drones), usando 19.7 drones a menos.
- **DT / patamares**: serviço a -0.1 p.p. de SLA e -1.0 min de MMT do oráculo de frota fixa (85 drones), usando 11.9 drones a menos.
- **DT / markov**: serviço a +0.2 p.p. de SLA e +0.2 min de MMT do oráculo de frota fixa (95 drones), usando 21.3 drones a menos.
- **DT / choque**: serviço a -0.3 p.p. de SLA e -0.3 min de MMT do oráculo de frota fixa (90 drones), usando 16.7 drones a menos.
- **DT@50min / estacionario**: serviço a +1.2 p.p. de SLA e +2.1 min de MMT do oráculo de frota fixa (90 drones), usando 23.6 drones a menos.
- **DT@50min / patamares**: perde +12.2 p.p. de SLA e +14.5 min de MMT frente ao oráculo de frota fixa (85 drones).
- **DT@50min / markov**: perde +19.7 p.p. de SLA e +22.5 min de MMT frente ao oráculo de frota fixa (95 drones).
- **DT@50min / choque**: perde +7.8 p.p. de SLA e +9.6 min de MMT frente ao oráculo de frota fixa (90 drones).
- **DT_informado@50min / estacionario**: serviço a +1.2 p.p. de SLA e +2.1 min de MMT do oráculo de frota fixa (90 drones), usando 23.6 drones a menos.
- **DT_informado@50min / patamares**: serviço a +0.8 p.p. de SLA e +0.6 min de MMT do oráculo de frota fixa (85 drones), usando 15.8 drones a menos.
- **DT_informado@50min / markov**: serviço a +2.0 p.p. de SLA e +3.7 min de MMT do oráculo de frota fixa (95 drones), usando 25.1 drones a menos.
- **DT_informado@50min / choque**: serviço a +0.7 p.p. de SLA e +2.0 min de MMT do oráculo de frota fixa (90 drones), usando 21.4 drones a menos.
- **Agente(dqn_sem_dt_v4_seed42,v4) / estacionario**: serviço a +0.3 p.p. de SLA e +0.6 min de MMT do oráculo de frota fixa (90 drones), usando 22.3 drones a menos.
- **Agente(dqn_sem_dt_v4_seed42,v4) / patamares**: serviço a +0.9 p.p. de SLA e +0.9 min de MMT do oráculo de frota fixa (85 drones), usando 15.7 drones a menos.
- **Agente(dqn_sem_dt_v4_seed42,v4) / markov**: serviço a +0.4 p.p. de SLA e +0.9 min de MMT do oráculo de frota fixa (95 drones), usando 24.2 drones a menos.
- **Agente(dqn_sem_dt_v4_seed42,v4) / choque**: serviço a -0.3 p.p. de SLA e +0.1 min de MMT do oráculo de frota fixa (90 drones), usando 19.6 drones a menos.
- **Agente(dqn_sem_dt_v4_seed43,v4) / estacionario**: serviço a +0.1 p.p. de SLA e +0.5 min de MMT do oráculo de frota fixa (90 drones), usando 23.0 drones a menos.
- **Agente(dqn_sem_dt_v4_seed43,v4) / patamares**: serviço a -0.4 p.p. de SLA e -0.5 min de MMT do oráculo de frota fixa (85 drones), usando 15.3 drones a menos.
- **Agente(dqn_sem_dt_v4_seed43,v4) / markov**: serviço a +0.6 p.p. de SLA e +0.4 min de MMT do oráculo de frota fixa (95 drones), usando 22.1 drones a menos.
- **Agente(dqn_sem_dt_v4_seed43,v4) / choque**: serviço a -0.6 p.p. de SLA e +0.0 min de MMT do oráculo de frota fixa (90 drones), usando 20.3 drones a menos.
- **Agente(dqn_sem_dt_v3_seed42,v3) / estacionario**: serviço a +0.6 p.p. de SLA e +1.2 min de MMT do oráculo de frota fixa (90 drones), usando 22.7 drones a menos.
- **Agente(dqn_sem_dt_v3_seed42,v3) / patamares**: serviço a +1.0 p.p. de SLA e +2.1 min de MMT do oráculo de frota fixa (85 drones), usando 16.2 drones a menos.
- **Agente(dqn_sem_dt_v3_seed42,v3) / markov**: serviço a +0.3 p.p. de SLA e +1.1 min de MMT do oráculo de frota fixa (95 drones), usando 25.3 drones a menos.
- **Agente(dqn_sem_dt_v3_seed42,v3) / choque**: serviço a +0.1 p.p. de SLA e +0.8 min de MMT do oráculo de frota fixa (90 drones), usando 20.7 drones a menos.
- **Agente(dqn_sem_dt_v2_seed42,v2) / estacionario**: serviço a +0.5 p.p. de SLA e +0.9 min de MMT do oráculo de frota fixa (90 drones), usando 22.1 drones a menos.
- **Agente(dqn_sem_dt_v2_seed42,v2) / patamares**: serviço a +0.9 p.p. de SLA e +1.4 min de MMT do oráculo de frota fixa (85 drones), usando 15.5 drones a menos.
- **Agente(dqn_sem_dt_v2_seed42,v2) / markov**: serviço a +0.8 p.p. de SLA e +1.6 min de MMT do oráculo de frota fixa (95 drones), usando 24.0 drones a menos.
- **Agente(dqn_sem_dt_v2_seed42,v2) / choque**: serviço a +0.1 p.p. de SLA e +0.5 min de MMT do oráculo de frota fixa (90 drones), usando 19.4 drones a menos.

## 8. Como reproduzir

```bash
cd rl
python3 sem_dt/treinar.py --obs-version v4 --timesteps 200000 --seeds 42 43
python3 sem_dt/avaliar.py \
  --regimes estacionario patamares markov choque \
  --seeds 1 2 3 4 5 6 7 8 9 10 \
  --politicas estatico:60 reativa dt dt:50 dt_informado:50 agente:sem_dt/modelos/dqn_sem_dt_v4_seed42.zip:v4 agente:sem_dt/modelos/dqn_sem_dt_v4_seed43.zip:v4 agente:sem_dt/modelos/dqn_sem_dt_v3_seed42.zip:v3 agente:sem_dt/modelos/dqn_sem_dt_v2_seed42.zip:v2
```

> Limitações: a emulação é validada contra os CSVs do simulador Java, mas as conclusões valem primeiro para este ambiente; os regimes `markov`/`choque` são sintéticos e documentados em `regimes.py`; o oráculo hindsight é otimista por construção.
