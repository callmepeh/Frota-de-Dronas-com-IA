#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Preditor de picos de demanda — BASELINE ESTATÍSTICO (não é aprendizado profundo).

Não há rede neural nem treinamento aqui: a previsão é uma média móvel
exponencial (EWMA) do AD somada a uma tendência recente, comparada a um limiar
de pico (percentil 20 do AD histórico). É um baseline transparente de
previsão de picos, pensado para ser auditável e rápido.

Conceito central: em `DiscreteSimMain.getDynamicAD`, o AD é o intervalo médio
entre chegadas de pedidos. Portanto AD MENOR = MAIS pedidos por unidade de
tempo = MAIOR demanda. Um "pico de demanda" é detectado quando o AD previsto
cai abaixo do limiar (percentil 20 do histórico), isto é, no quintil de maior
demanda.

Entradas (CSVs já existentes do simulador, separador ";" e decimal "."):
    ../ad_mmt_log_dynamic_run.csv       -> Time(ms), CurrentAD, MeanMissionTime
    ../system_state_log_dynamic_run.csv -> Time(ms), AD, MMT, QueueSize, frota...

Saídas (não apaga nem sobrescreve outros resultados do projeto):
    picos_preditos.csv            série temporal com previsão e rótulos de pico
    grafico_predicao_picos.png    AD observado/suavizado/previsto + limiar + picos
    README_PREDITOR_PICOS.md      documentação curta do método e do uso operacional

Uso:
    python3 rl/preditor_picos.py

Método, passo a passo
---------------------
1. Lê os dois logs e detecta automaticamente qual coluna é Time, AD, MMT e
   QueueSize (os nomes variam: CurrentAD/AD, MeanMissionTime/MMT).
2. Descarta amostras sem AD válido (AD <= 0), pois AD nulo não informa demanda.
3. Reamostra o AD em uma grade fixa de 5 min (DT_DECISION_INTERVAL = 300000 ms),
   usando a MEDIANA das chegadas do intervalo. O log de chegadas traz uma
   amostra exponencial por pedido, ruidosa; a mediana do intervalo aproxima o
   AD médio vigente e reduz o ruído sem esconder o ciclo de demanda.
4. Filtra a série com EWMA (alpha configurável) -> AD_suavizado.
5. Estima a tendência recente pela inclinação da reta ajustada aos últimos
   `TREND_WINDOW` pontos suavizados.
6. AD_previsto[t] = EWMA[t-1] + tendência[t-1]: previsão UM passo à frente
   (5 min), usando somente informação disponível até t-1 (causal).
7. limiar_pico = percentil 20 do AD histórico (quintil de maior demanda).
8. pico_observado = AD_observado < limiar; pico_previsto = AD_previsto < limiar.
9. Compara previsão x observação (acertos, falsos alarmes, precisão/recall/F1).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Configuração
# ---------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent          # .../drone-delivery-sim-master-versao3/rl
SIM_DIR = HERE.parent                           # .../drone-delivery-sim-master-versao3

LOGS = (
    SIM_DIR / "ad_mmt_log_dynamic_run.csv",
    SIM_DIR / "system_state_log_dynamic_run.csv",
)

OUT_CSV = HERE / "picos_preditos.csv"
OUT_PNG = HERE / "grafico_predicao_picos.png"
OUT_MD = HERE / "README_PREDITOR_PICOS.md"

# Grade de decisão do simulador (DT_DECISION_INTERVAL do config.properties).
DECISION_MS = 300_000.0

EWMA_ALPHA = 0.25       # peso da amostra mais recente na suavização
TREND_WINDOW = 4        # pontos suavizados usados na inclinação da tendência
TREND_DAMPING = 1.0     # 1.0 = projeta uma inclinação completa (1 passo à frente)
PEAK_PERCENTILE = 20.0  # limiar de pico: quintil de menor AD (maior demanda)
# O log de chegadas traz UMA amostra exponencial por pedido (~5 por intervalo de
# 5 min), então o AD bruto é ruidoso. Para ROTULAR o pico observado usamos uma
# mediana centrada de 3 intervalos (15 min) — redução de ruído retrospectiva, que
# NÃO entra na previsão. A previsão (AD_previsto) continua estritamente causal.
OBS_LEVEL_WINDOW = 3

# Tolerância para casar o log de estado (QueueSize) com a grade de 5 min.
QUEUE_MERGE_TOL_MS = DECISION_MS / 2

# Candidatos de nome de coluna — a detecção automática evita depender do arquivo.
TIME_CANDIDATES = ("time(ms)", "time", "tempo(ms)", "timestamp", "tempo")
AD_CANDIDATES = ("currentad", "ad", "admedio", "meanad", "interarrival")
MMT_CANDIDATES = ("meanmissiontime", "mmt", "mmt(min)", "missiontime")
QUEUE_CANDIDATES = ("queuesize", "queue", "fila", "filatamanho")


# ---------------------------------------------------------------------------
# 1) Leitura e detecção automática de colunas
# ---------------------------------------------------------------------------
def _norm(name: str) -> str:
    """Normaliza o nome da coluna: 'Time(ms)' -> 'time(ms)'."""
    return str(name).strip().lower()


def detect_columns(columns) -> dict[str, str | None]:
    """Encontra Time, AD, MMT e QueueSize por nome, tolerando variações.

    Os dois CSVs do simulador usam nomes diferentes para o mesmo conceito
    (CurrentAD no log de chegadas, AD no log de estado); a detecção aqui faz
    o script funcionar com qualquer um dos dois arquivos, sozinho ou junto.
    """
    found: dict[str, str | None] = {}
    for key, candidates in (("time", TIME_CANDIDATES), ("ad", AD_CANDIDATES),
                            ("mmt", MMT_CANDIDATES), ("queue", QUEUE_CANDIDATES)):
        found[key] = None
        for col in columns:
            if _norm(col) in candidates:
                found[key] = col
                break
    return found


def load_log(path: Path) -> pd.DataFrame:
    """Lê um CSV do simulador e devolve um frame normalizado.

    Separador ";" e decimal "." conforme os arquivos do projeto. Colunas
    ausentes viram NaN: o script não falha se o arquivo não tiver fila ou MMT.
    """
    df = pd.read_csv(path, sep=";", decimal=".")
    cols = detect_columns(df.columns)
    if cols["time"] is None:
        raise SystemExit(f"[erro] {path.name}: coluna de tempo não encontrada "
                         f"(colunas: {list(df.columns)})")
    out = pd.DataFrame({
        "Time(ms)": pd.to_numeric(df[cols["time"]], errors="coerce"),
        "AD": pd.to_numeric(df[cols["ad"]], errors="coerce") if cols["ad"] else np.nan,
        "MMT_ms": pd.to_numeric(df[cols["mmt"]], errors="coerce") if cols["mmt"] else np.nan,
        "QueueSize": pd.to_numeric(df[cols["queue"]], errors="coerce") if cols["queue"] else np.nan,
    })
    out["origem"] = path.name
    print(f"   {path.name}: {len(out)} linhas | "
          f"Time='{cols['time']}' AD='{cols['ad']}' "
          f"MMT='{cols['mmt']}' fila='{cols['queue']}'")
    return out


# ---------------------------------------------------------------------------
# 2-3) Consolidação da série e reamostragem em 5 min
# ---------------------------------------------------------------------------
def build_series() -> pd.DataFrame:
    """Junta os logs e reamostra o AD na grade de decisão do simulador.

    - AD e MMT vêm do(s) arquivo(s) que realmente têm valores (> 0). No log
      `system_state_log_dynamic_run.csv` essas colunas existem mas estão
      zeradas, então apenas o `ad_mmt_log_dynamic_run.csv` contribui.
    - QueueSize vem do log de estado, casado pelo tempo mais próximo, e é
      agregado por mediana dentro de cada intervalo de 5 min.
    """
    frames = [load_log(p) for p in LOGS if p.is_file()]
    if not frames:
        raise SystemExit("[erro] nenhum log encontrado: " + ", ".join(str(p) for p in LOGS))
    raw = pd.concat(frames, ignore_index=True).sort_values("Time(ms)").reset_index(drop=True)

    # --- AD: só amostras válidas; AD <= 0 não representa demanda ---
    ad = raw.loc[raw["AD"].notna() & (raw["AD"] > 0), ["Time(ms)", "AD"]].copy()
    if ad.empty:
        raise SystemExit("[erro] nenhuma amostra de AD válida (AD > 0) nos logs.")
    ad["bin"] = np.floor(ad["Time(ms)"] / DECISION_MS).astype(np.int64)

    # Mediana por intervalo de 5 min: média robusta do AD do período.
    grp = ad.groupby("bin")["AD"]
    serie = pd.DataFrame({
        "AD_observado": grp.median(),
        "AD_amostras": grp.size(),
    }).reset_index()
    serie["Time(ms)"] = (serie["bin"] + 0.5) * DECISION_MS  # centro do intervalo

    # --- QueueSize: do log de estado, pelo tempo mais próximo ---
    q = raw.loc[raw["QueueSize"].notna(), ["Time(ms)", "QueueSize"]].copy()
    if not q.empty:
        q["bin"] = np.floor(q["Time(ms)"] / DECISION_MS).astype(np.int64)
        q = q.groupby("bin")["QueueSize"].median().rename("QueueSize")
        serie = serie.merge(q, on="bin", how="left")
    else:
        serie["QueueSize"] = np.nan

    # --- MMT: registros de entrega têm MMT por pedido; usa a mediana do bin ---
    mmt = raw.loc[raw["MMT_ms"].notna() & (raw["MMT_ms"] > 0), ["Time(ms)", "MMT_ms"]].copy()
    if not mmt.empty:
        mmt["bin"] = np.floor(mmt["Time(ms)"] / DECISION_MS).astype(np.int64)
        mmt = mmt.groupby("bin")["MMT_ms"].median().rename("MMT_ms")
        serie = serie.merge(mmt, on="bin", how="left")
    else:
        serie["MMT_ms"] = np.nan

    serie = serie.sort_values("Time(ms)").reset_index(drop=True)
    print(f"   série consolidada: {len(serie)} intervalos de {DECISION_MS/60000:.0f} min "
          f"({serie['Time(ms)'].min()/3.6e6:.2f}h a {serie['Time(ms)'].max()/3.6e6:.2f}h)")
    return serie


# ---------------------------------------------------------------------------
# 4-8) EWMA, tendência, previsão, limiar e rótulos de pico
# ---------------------------------------------------------------------------
def ewma(values: np.ndarray, alpha: float) -> np.ndarray:
    """Média móvel exponencial causal: y[t] = a*x[t] + (1-a)*y[t-1]."""
    out = np.empty_like(values, dtype=float)
    acc = values[0]
    for i, x in enumerate(values):
        acc = alpha * x + (1.0 - alpha) * acc
        out[i] = acc
    return out


def recent_trend(smoothed: np.ndarray, i: int, window: int) -> float:
    """Inclinação (unidades de AD por passo) dos últimos `window` pontos.

    Usa apenas índices <= i (passado), com regressão linear simples. Sem
    pontos suficientes, devolve 0 (previsão "sem tendência").
    """
    ini = max(0, i - window + 1)
    y = smoothed[ini:i + 1]
    if len(y) < 3:
        return 0.0
    x = np.arange(len(y), dtype=float)
    # inclinação de mínimos quadrados de y contra o índice do passo
    return float(np.polyfit(x, y, 1)[0])


def predict(serie: pd.DataFrame) -> pd.DataFrame:
    """Aplica o baseline estatístico e produz a tabela final de previsão."""
    ad = serie["AD_observado"].to_numpy(dtype=float)

    # (3b) Nível observado da demanda: mediana centrada de 15 min. É a versão
    #      "limpa" do AD usada para dizer se houve pico de fato; sem ela, um
    #      único intervalo ruidoso seria contado como pico.
    serie["AD_nivel_observado"] = (serie["AD_observado"]
                                   .rolling(OBS_LEVEL_WINDOW, center=True,
                                            min_periods=1)
                                   .median())
    nivel = serie["AD_nivel_observado"].to_numpy(dtype=float)

    # (4) Suavização EWMA causal — reduz o ruído de amostragem do AD
    serie["AD_suavizado"] = ewma(ad, EWMA_ALPHA)

    # (5-6) Previsão um passo à frente, estritamente causal:
    #        AD_previsto[t] usa suavizado e tendência calculados até t-1.
    suave = serie["AD_suavizado"].to_numpy(dtype=float)
    prev = np.full(len(serie), np.nan)
    for t in range(1, len(serie)):
        slope = recent_trend(suave, t - 1, TREND_WINDOW)
        prev[t] = suave[t - 1] + TREND_DAMPING * slope
    serie["AD_previsto"] = np.clip(prev, ad.min(), ad.max())

    # (7) Limiar de pico: percentil 20 do AD histórico (quintil de menor AD =
    #     maior demanda). É um limiar global do lote analisado; num uso online
    #     ele seria recalculado sobre uma janela móvel (ver README).
    limiar = float(np.percentile(nivel, PEAK_PERCENTILE))
    serie["limiar_pico"] = limiar

    # (8) Rótulos: AD abaixo do limiar significa intervalo menor entre chegadas
    serie["pico_observado"] = (nivel < limiar).astype(int)
    serie["pico_previsto"] = np.where(serie["AD_previsto"].isna(), 0,
                                      (serie["AD_previsto"] < limiar).astype(int))

    # MMT em milissegundos -> minutos (coluna opcional)
    serie["MMT_minutos"] = serie["MMT_ms"] / 60_000.0
    return serie


# ---------------------------------------------------------------------------
# 9-10) Métricas de acerto da previsão
# ---------------------------------------------------------------------------
def count_episodes(flags: np.ndarray) -> int:
    """Número de episódios contíguos de pico (1 episódio != 1 intervalo)."""
    if len(flags) == 0:
        return 0
    return int(np.sum((flags == 1) & (np.r_[0, flags[:-1]] == 0)))


def evaluate_predictions(serie: pd.DataFrame) -> dict[str, float]:
    """Compara pico_previsto com pico_observado apenas onde há previsão.

    AD_previsto[t] é a previsão feita em t-1 para t, então cada linha avaliada
    é uma previsão um passo à frente (5 min de antecedência).
    """
    mask = serie["AD_previsto"].notna()
    obs = serie.loc[mask, "pico_observado"].to_numpy(dtype=int)
    prev = serie.loc[mask, "pico_previsto"].to_numpy(dtype=int)

    tp = int(np.sum((prev == 1) & (obs == 1)))
    fp = int(np.sum((prev == 1) & (obs == 0)))
    fn = int(np.sum((prev == 0) & (obs == 1)))
    tn = int(np.sum((prev == 0) & (obs == 0)))

    precisao = tp / (tp + fp) if (tp + fp) else float("nan")
    recall = tp / (tp + fn) if (tp + fn) else float("nan")
    f1 = (2 * precisao * recall / (precisao + recall)
          if (tp + fp) and (tp + fn) and (precisao + recall) > 0 else float("nan"))

    return {
        "intervalos_avaliados": int(mask.sum()),
        "acertos_TP": tp,
        "falsos_alarmes_FP": fp,
        "picos_perdidos_FN": fn,
        "verdadeiros_negativos_TN": tn,
        "precisao": precisao,
        "recall": recall,
        "f1": f1,
        "picos_observados_intervalos": int(obs.sum()),
        "picos_previstos_intervalos": int(prev.sum()),
        "picos_observados_episodios": count_episodes(obs),
        "picos_previstos_episodios": count_episodes(prev),
        "limiar_pico": float(serie["limiar_pico"].iloc[0]),
    }


# ---------------------------------------------------------------------------
# 11) Saídas: CSV e gráfico
# ---------------------------------------------------------------------------
CSV_COLUMNS = ["Time(ms)", "AD_observado", "AD_nivel_observado", "AD_suavizado",
               "AD_previsto", "limiar_pico", "pico_observado", "pico_previsto",
               "QueueSize", "MMT_minutos"]


def write_csv(serie: pd.DataFrame, path: Path) -> None:
    """Grava o CSV com separador ';' e decimal '.' (mesmo padrão do projeto)."""
    df = serie[CSV_COLUMNS + ["AD_amostras"] if "AD_amostras" in serie else CSV_COLUMNS].copy()
    # Arredonda apenas para leitura; os rótulos (0/1) continuam inteiros.
    for col in ("AD_observado", "AD_nivel_observado", "AD_suavizado",
                "AD_previsto", "limiar_pico"):
        df[col] = df[col].round(4)
    df["MMT_minutos"] = df["MMT_minutos"].round(4)
    df["QueueSize"] = df["QueueSize"].round(3)
    df.to_csv(path, sep=";", decimal=".", index=False, float_format="%.4f")
    print(f">> CSV salvo em {path} ({len(df)} linhas)")


def plot(serie: pd.DataFrame, path: Path, metricas: dict[str, float]) -> None:
    """Gera a figura: AD observado/suavizado/previsto, limiar e picos previstos."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t_h = serie["Time(ms)"].to_numpy() / 3_600_000.0
    limiar = metricas["limiar_pico"]
    prev_flags = serie["pico_previsto"].to_numpy(dtype=int)
    obs_flags = serie["pico_observado"].to_numpy(dtype=int)

    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(13, 9), sharex=True,
                                  gridspec_kw={"height_ratios": [2.2, 1.0]})

    # --- (a) AD: observado (ruidoso), suavizado e previsto ---
    ax.plot(t_h, serie["AD_observado"], color="lightgray", lw=0.9,
            label="AD observado (mediana por intervalo de 5 min)")
    ax.plot(t_h, serie["AD_nivel_observado"], color="tab:gray", lw=1.1, ls=":",
            label=f"Nível observado (mediana centrada {OBS_LEVEL_WINDOW*5} min)")
    ax.plot(t_h, serie["AD_suavizado"], color="tab:blue", lw=1.4,
            label=f"AD suavizado (EWMA α={EWMA_ALPHA})")
    ax.plot(t_h, serie["AD_previsto"], color="tab:orange", lw=1.4, ls="--",
            label="AD previsto (EWMA + tendência, 1 passo à frente)")
    ax.axhline(limiar, color="tab:red", ls=":", lw=1.6,
               label=f"Limiar de pico (P{PEAK_PERCENTILE:.0f} do AD={limiar:,.0f} ms)")

    # Regiões destacadas onde o script PREVÊ pico (AD previsto abaixo do limiar)
    ax.fill_between(t_h, 0, 1, where=prev_flags == 1, transform=ax.get_xaxis_transform(),
                    color="tab:red", alpha=0.12, step="mid",
                    label="Pico previsto (AD previsto < limiar)")
    # Pontos onde o pico foi de fato observado (para conferência visual)
    ax.scatter(t_h[obs_flags == 1], serie["AD_nivel_observado"].to_numpy()[obs_flags == 1],
               s=12, color="black", zorder=5, label="Pico observado")

    ax.set_ylabel("AD — intervalo médio entre chegadas (ms)")
    ax.set_title("Preditor de picos de demanda (baseline estatístico: EWMA + tendência + P20)")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=8, loc="upper left", ncol=2)
    ax.grid(alpha=0.25)
    ax.text(0.99, 0.02,
            f"picos observados={metricas['picos_observados_episodios']} | "
            f"previstos={metricas['picos_previstos_episodios']} | "
            f"TP={metricas['acertos_TP']} FP={metricas['falsos_alarmes_FP']} "
            f"FN={metricas['picos_perdidos_FN']} | F1={metricas['f1']:.2f}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))

    # --- (b) contexto operacional: fila e MMT (em minutos) ---
    if serie["QueueSize"].notna().any():
        ax2.plot(t_h, serie["QueueSize"], color="tab:green", lw=1.3, label="QueueSize (fila)")
    ax2.set_ylabel("Fila (pedidos)", color="tab:green")
    ax2.tick_params(axis="y", labelcolor="tab:green")
    ax2.grid(alpha=0.25)
    ax2.fill_between(t_h, 0, 1, where=prev_flags == 1, transform=ax2.get_xaxis_transform(),
                     color="tab:red", alpha=0.10, step="mid")

    if serie["MMT_minutos"].notna().any():
        ax3 = ax2.twinx()
        ax3.plot(t_h, serie["MMT_minutos"], color="tab:purple", lw=1.1, alpha=0.85,
                 label="MMT (min)")
        ax3.set_ylabel("MMT (min)", color="tab:purple")
        ax3.tick_params(axis="y", labelcolor="tab:purple")
        ax3.axhline(80, color="tab:red", ls=":", lw=1.2, label="SLA (80 min)")

    ax2.set_xlabel("Tempo de simulação (h)")
    ax2.set_title("Contexto: fila de pedidos e tempo médio de missão (MMT)")

    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print(f">> Gráfico salvo em {path}")


# ---------------------------------------------------------------------------
# 12) README
# ---------------------------------------------------------------------------
README = """# Preditor de picos de demanda (baseline estatístico)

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
3. **Suavização EWMA** (`alpha={alpha}`) — `AD_suavizado` (esta é causal).
4. **Tendência recente** — inclinação da reta ajustada aos últimos
   `{trend}` pontos suavizados.
5. **Previsão causal de 1 passo (5 min)** — `AD_previsto[t] = EWMA[t-1] +
   tendência[t-1]`; nada do futuro entra no cálculo.
6. **Limiar de pico** — percentil {pct:.0f} do AD histórico
   (`limiar_pico` ≈ {limiar:.0f} ms neste lote). **AD menor = intervalo menor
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

- Picos observados: **{obs_ep}** episódios ({obs_bins} intervalos de 5 min).
- Picos previstos: **{prev_ep}** episódios ({prev_bins} intervalos de 5 min).
- Acertos (TP): **{tp}** | Falsos alarmes (FP): **{fp}** | Picos perdidos (FN): **{fn}**.
- Precisão: **{prec}** | Recall: **{rec}** | F1: **{f1}**.

A previsão é de apenas um passo à frente (5 min), no mesmo ritmo das decisões
do controlador. Ela NÃO promete antecipar o pico com horas de folga; serve
como sinal de curto prazo, barato e explicável.

## Limitações registradas

- O limiar é o percentil {pct:.0f} do AD de todo o lote analisado (adequado a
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
"""


def write_readme(path: Path, metricas: dict[str, float]) -> None:
    """Escreve o README com o método, os números e o uso operacional."""
    path.write_text(README.format(
        alpha=EWMA_ALPHA, trend=TREND_WINDOW, pct=PEAK_PERCENTILE,
        limiar=metricas["limiar_pico"],
        obs_ep=metricas["picos_observados_episodios"],
        obs_bins=metricas["picos_observados_intervalos"],
        prev_ep=metricas["picos_previstos_episodios"],
        prev_bins=metricas["picos_previstos_intervalos"],
        tp=metricas["acertos_TP"], fp=metricas["falsos_alarmes_FP"],
        fn=metricas["picos_perdidos_FN"],
        prec=f"{metricas['precisao']:.1%}" if metricas["precisao"] == metricas["precisao"] else "n/d",
        rec=f"{metricas['recall']:.1%}" if metricas["recall"] == metricas["recall"] else "n/d",
        f1=(f"{metricas['f1']:.3f}"
            if metricas["f1"] == metricas["f1"] else "n/d"),
    ), encoding="utf-8")
    print(f">> README salvo em {path}")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> int:
    print("== Preditor de picos de demanda (baseline estatístico) ==")
    print("1) Lendo logs do simulador:")
    serie = build_series()

    print(f"2) Suavizando (EWMA α={EWMA_ALPHA}) e prevendo 1 passo "
          f"({DECISION_MS/60000:.0f} min) com tendência de {TREND_WINDOW} pontos")
    serie = predict(serie)
    metricas = evaluate_predictions(serie)

    # (11) Saídas — apenas os arquivos deste preditor são escritos.
    write_csv(serie, OUT_CSV)
    plot(serie, OUT_PNG, metricas)
    write_readme(OUT_MD, metricas)

    def fmt(x, spec=".3f"):
        return format(x, spec) if x == x else "n/d"

    print("\n== Resultado ==")
    print(f"   limiar de pico (P{PEAK_PERCENTILE:.0f} do AD) : "
          f"{metricas['limiar_pico']:,.1f} ms")
    print(f"   picos observados   : {metricas['picos_observados_episodios']} episódios "
          f"({metricas['picos_observados_intervalos']} intervalos)")
    print(f"   picos previstos    : {metricas['picos_previstos_episodios']} episódios "
          f"({metricas['picos_previstos_intervalos']} intervalos)")
    print(f"   acertos (TP)       : {metricas['acertos_TP']}")
    print(f"   falsos alarmes (FP): {metricas['falsos_alarmes_FP']}")
    print(f"   picos perdidos (FN): {metricas['picos_perdidos_FN']}")
    print(f"   precisão / recall / F1: {fmt(metricas['precisao'], '.1%')} / "
          f"{fmt(metricas['recall'], '.1%')} / {fmt(metricas['f1'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
