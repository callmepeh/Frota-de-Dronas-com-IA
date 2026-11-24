#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Avaliação QR-DQN × preditor de picos de demanda (análise, sem novo treino).

O que este script faz
---------------------
1. Carrega o checkpoint QR-DQN JÁ TREINADO (nenhum treinamento é executado).
2. Roda os mesmos cenários do avaliador atual (`evaluate_rl.py`): mesmas seeds,
   mesmo ambiente Gymnasium, mesma função de decisão determinística. Reusa
   `run_episode`/`decide_rl` para não duplicar nem alterar a lógica do ambiente.
3. Lê `rl/picos_preditos.csv` (saída do preditor estatístico) e sincroniza o
   sinal de pico pelo tempo mais próximo de cada decisão.
4. Registra, para cada instante de decisão, o estado operacional, a ação
   escolhida pelo QR-DQN e se aquele instante caiu em período previsto como pico.
5. Compara o comportamento do QR-DQN dentro e fora de picos previstos e grava
   CSV de decisões, resumo, gráfico de 3 painéis e README.

IMPORTANTE — o que este experimento NÃO prova
---------------------------------------------
O QR-DQN foi treinado ANTES do preditor existir e nunca viu o sinal de pico.
A observação continua com 11 dimensões (a original). O preditor é usado apenas
como sinal EXTERNO de análise: verificamos se as decisões coincidem com picos
previstos, não que o agente tenha aprendido a antecipá-los.

Uso:
    python3 rl/preditor_picos.py
    python3 rl/evaluate_qrdqn_com_preditor.py \\
        --algo qrdqn --model rl/modelos/qrdqn_drone_fleet_v2.zip \\
        --seeds 1 2 3 4 5 --out-dir rl/rl_resultados/qrdqn_com_preditor
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # permite importar os módulos do diretório rl/

from drone_fleet_env import load_params                 # noqa: E402  (mesmo ambiente)
from evaluate_rl import SLA_MIN, decide_rl, run_episode  # noqa: E402  (mesmo avaliador)

# ---------------------------------------------------------------------------
# Caminhos
# ---------------------------------------------------------------------------
PREDITOR_CSV = HERE / "picos_preditos.csv"
MODELO_PADRAO = HERE / "modelos" / "qrdqn_drone_fleet_v2.zip"
OUT_DIR_PADRAO = HERE / "rl_resultados" / "qrdqn_com_preditor"

# O modelo pedido pode não existir (o repositório guarda os checkpoints QR-DQN da
# rodada experimental em rl_resultados/experimentos/qrdqn/<run>/modelos/). A
# busca abaixo aceita esse caminho alternativo sem alterar nada do modelo.
MODELO_FALLBACKS = (
    HERE / "modelos",
    HERE / "rl_resultados" / "experimentos" / "qrdqn",
)

# Sincronização temporal e janela de análise do "aumento de frota".
MERGE_TOL_MS = 300_000.0     # tolerância de ±5 min (1 passo de decisão)
FLEET_RESPONSE_STEPS = 12    # procura aumento de frota em até 60 min (12 passos)

# Colunas da observação do checkpoint QR-DQN v2 — NÃO alterar.
OBS_DIM_ESPERADO = 11


# ---------------------------------------------------------------------------
# 1) Localização e carga do checkpoint QR-DQN
# ---------------------------------------------------------------------------
def resolve_model(path: Path | None) -> Path:
    """Encontra o checkpoint QR-DQN existente, sem treinar nada.

    Ordem: caminho informado -> rl/modelos/qrdqn*.zip ->
    rl_resultados/experimentos/qrdqn/*/modelos/qrdqn_seed*.zip.
    Arquivos `*_last.zip` são ignorados (o projeto salva o melhor por validação
    no arquivo sem sufixo).
    """
    if path is not None:
        if path.is_file():
            return path
        print(f"[aviso] checkpoint não encontrado: {path}")
    for base in MODELO_FALLBACKS:
        if not base.is_dir():
            continue
        cands = sorted(p for p in base.rglob("qrdqn*.zip")
                       if p.is_file() and not p.stem.endswith("_last"))
        if cands:
            print(f"[aviso] usando checkpoint QR-DQN disponível: {cands[0]}")
            return cands[0]
    raise SystemExit(
        "Nenhum checkpoint QR-DQN encontrado. Treine uma vez com "
        "`python3 rl/train_rl.py --algo qrdqn` e informe --model.")


def load_qrdqn(path: Path):
    """Carrega o QR-DQN e confere que o espaço de observação é o original (11)."""
    try:
        from sb3_contrib import QRDQN
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("QR-DQN requer sb3-contrib: pip install -r rl/requirements.txt") from exc
    model = QRDQN.load(path)
    obs_shape = tuple(model.observation_space.shape)
    if obs_shape != (OBS_DIM_ESPERADO,):
        raise SystemExit(
            f"[erro] o checkpoint espera observação {obs_shape}, "
            f"mas este avaliador usa o estado original de {OBS_DIM_ESPERADO} "
            f"dimensões. Nada foi alterado no modelo.")
    print(f"   QR-DQN carregado: {path.name} | obs={obs_shape} | "
          f"ações={model.action_space.n}")
    return model


# ---------------------------------------------------------------------------
# 2) Sinal do preditor e sincronização temporal
# ---------------------------------------------------------------------------
def load_predictions() -> pd.DataFrame:
    """Lê picos_preditos.csv; se ausente, executa o preditor automaticamente."""
    if not PREDITOR_CSV.is_file():
        print(f"[aviso] {PREDITOR_CSV.name} não encontrado — executando o preditor...")
        import preditor_picos
        preditor_picos.main()
    df = pd.read_csv(PREDITOR_CSV, sep=";", decimal=".")
    print(f"   preditor: {len(df)} intervalos de 5 min "
          f"({df['pico_previsto'].sum()} com pico previsto)")
    return df.sort_values("Time(ms)").reset_index(drop=True)


def sync_predictions(decisions: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    """Associa a cada decisão a previsão de tempo MAIS PRÓXIMO (±5 min).

    Usa merge_asof direcional? Não: comparamos a decisão com o intervalo
    anterior e o seguinte da grade do preditor e ficamos com o mais próximo,
    registrando também a distância temporal usada na sincronização.
    """
    dpred = pred[["Time(ms)", "AD_observado", "AD_suavizado", "AD_previsto",
                  "limiar_pico", "pico_previsto", "pico_observado", "QueueSize",
                  "MMT_minutos"]].rename(columns={
        "Time(ms)": "Tpred",              # renomeado: evita colisão com a chave
        "AD_observado": "AD_obs_preditor",
        "AD_suavizado": "AD_suavizado_preditor",
        "AD_previsto": "AD_previsto_preditor",
        "QueueSize": "Fila_preditor",
        "MMT_minutos": "MMT_preditor_min",
        "pico_observado": "pico_observado_preditor",
    })
    dec = decisions.sort_values("Time(ms)").reset_index(drop=True)
    # "Tempo mais próximo": consulta o intervalo anterior e o posterior da grade
    # do preditor e fica com o de menor |Δt| (tolerância de ±5 min).
    back = pd.merge_asof(dec, dpred, left_on="Time(ms)", right_on="Tpred",
                         direction="backward", tolerance=MERGE_TOL_MS)
    fwd = pd.merge_asof(dec, dpred, left_on="Time(ms)", right_on="Tpred",
                        direction="forward", tolerance=MERGE_TOL_MS)
    d_back = (dec["Time(ms)"].to_numpy() - back["Tpred"].to_numpy())
    d_fwd = (fwd["Tpred"].to_numpy() - dec["Time(ms)"].to_numpy())
    # Se só um dos lados tem correspondência dentro da tolerância, usa esse lado;
    # havendo os dois, fica com a menor distância temporal.
    pick_fwd = np.where(np.isnan(d_fwd), False,
                        np.isnan(d_back) | (d_fwd < d_back))
    merged = pd.DataFrame(dec)
    for col in dpred.columns:
        if col == "Tpred":
            continue
        merged[col] = np.where(pick_fwd, fwd[col].to_numpy(), back[col].to_numpy())
    merged["sync_dt_ms"] = np.where(pick_fwd, d_fwd, d_back)
    merged["sync_ok"] = merged["pico_previsto"].notna()
    merged["pico_previsto"] = (pd.to_numeric(merged["pico_previsto"], errors="coerce")
                                .fillna(0).astype(int))
    for col in ("AD_previsto_preditor", "AD_suavizado_preditor",
                "AD_obs_preditor", "limiar_pico"):
        if col in merged:
            merged[col] = pd.to_numeric(merged[col], errors="coerce")
    return merged


# ---------------------------------------------------------------------------
# 3) Execução dos cenários (mesma lógica de evaluate_rl.run_episode)
# ---------------------------------------------------------------------------
def run_seed(model, P, seed: int) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Roda um episódio e devolve (resumo do avaliador, série, decisões).

    A decisão vem de `decide_rl` (o mesmo usado em evaluate_rl.py). Envolvemos
    o decisor apenas para registrar o estado e a ação no instante da decisão;
    a lógica do ambiente e da política não é alterada.
    """
    decisoes: list[dict] = []

    def decide(obs, core, env):
        action, _ = decide_rl(model, obs, core, env)
        decisoes.append({
            "Seed": seed,
            "Time(ms)": float(core.proc_t),
            "AD_observado": float(core.ad_of(core.proc_t)),   # AD instantâneo (ms)
            "Fila": int(len(core.queue)),
            "Frota_operacional": int(core.operational()),
            "Drones_alugados": int(core.rented_op),
            "MMT_min": float(env.mmt_ewma / 60_000.0),        # EWMA do avaliador
            "Acao": int(action),
            "Delta_frota_acao": int((-5, -3, -1, 0, 1, 3, 5)[int(action)]),
        })
        return action, None

    resumo, rows = run_episode("RL", decide, P, seed)
    serie = pd.DataFrame(rows)
    dec = pd.DataFrame(decisoes)
    # A série do avaliador e as decisões têm 1 linha por passo de decisão, na
    # mesma ordem: alinhamos pelo índice e usamos a frota PÓS-passo.
    dec["Frota_pos"] = serie["FrotaOp"].to_numpy()
    return resumo, serie, dec


# ---------------------------------------------------------------------------
# 4) Métricas: pico previsto x fora de pico e resposta de frota
# ---------------------------------------------------------------------------
def fleet_response_metrics(dec: pd.DataFrame) -> dict[str, float]:
    """Variação de frota após pico previsto e atraso até o aumento de frota.

    - `variacao_media_frota_proximo_passo`: Δ frota operacional do passo seguinte,
      médio apenas nas decisões com pico previsto.
    - `tempo_medio_ate_aumento_min`: para cada EPISÓDIO de pico previsto, procura
      o primeiro passo (até `FLEET_RESPONSE_STEPS`) em que a frota aumenta em
      relação ao passo anterior e mede o tempo decorrido.
    """
    frota = dec["Frota_pos"].to_numpy(dtype=float)
    pico = dec["pico_previsto"].to_numpy(dtype=int)
    d_frota = np.r_[np.nan, np.diff(frota)]

    em_pico = pico == 1
    prox = np.r_[d_frota[1:], np.nan]  # Δ até o passo seguinte

    variacao_media = float(np.nanmean(prox[em_pico])) if em_pico.any() else np.nan

    # Janela de 20 min (4 passos) para medir a reação típica também
    prox4 = np.full(len(frota), np.nan)
    for i in range(len(frota)):
        j = min(i + 4, len(frota) - 1)
        prox4[i] = frota[j] - frota[i]
    variacao_4passos = float(np.nanmean(prox4[em_pico])) if em_pico.any() else np.nan

    # Episódios de pico previsto e o primeiro aumento de frota depois deles
    starts = np.where((pico == 1) & (np.r_[0, pico[:-1]] == 0))[0]
    esperas = []
    for i0 in starts:
        for k in range(1, FLEET_RESPONSE_STEPS + 1):
            j = i0 + k
            if j >= len(frota):
                break
            if frota[j] > frota[j - 1]:
                esperas.append(k * 5.0)  # 5 min por passo de decisão
                break
    esperas = np.array(esperas, dtype=float) if esperas else np.array([np.nan])

    return {
        "Episodios_pico_previsto": int(len(starts)),
        "Variacao_frota_media_proximo_passo": variacao_media,
        "Variacao_frota_media_4passos": variacao_4passos,
        "Aumentos_frota_apos_pico": int(np.sum(~np.isnan(esperas)) if len(esperas) else 0),
        "Tempo_medio_ate_aumento_min": float(np.nanmean(esperas)) if len(esperas) else np.nan,
        "Tempo_mediano_ate_aumento_min": float(np.nanmedian(esperas)) if len(esperas) else np.nan,
    }


def compare_peak_periods(dec: pd.DataFrame) -> dict[str, float]:
    """Compara o comportamento do QR-DQN com e sem pico previsto."""
    pico = dec["pico_previsto"] == 1
    out: dict[str, float] = {
        "Decisoes_pico_previsto": int(pico.sum()),
        "Decisoes_fora_pico": int((~pico).sum()),
    }
    for col, prefix in (("Frota_operacional", "Frota"),
                        ("Fila", "Fila"),
                        ("MMT_min", "MMT"),
                        ("Drones_alugados", "Alugados"),
                        ("AD_observado", "AD")):
        for mask, suffix in ((pico, "pico"), (~pico, "fora")):
            vals = dec.loc[mask, col]
            out[f"{prefix}_media_{suffix}"] = float(vals.mean()) if len(vals) else np.nan
    # Ações: magnitude média do delta de frota pedido pelo agente
    for mask, suffix in ((pico, "pico"), (~pico, "fora")):
        d = dec.loc[mask, "Delta_frota_acao"]
        out[f"Delta_acao_abs_media_{suffix}"] = float(d.abs().mean()) if len(d) else np.nan
        out[f"Delta_acao_medio_{suffix}"] = float(d.mean()) if len(d) else np.nan
    return out


def build_summary(resumo: dict, dec: pd.DataFrame, pred_sync: pd.DataFrame) -> dict:
    """Monta a linha de resumo de uma seed (métricas pedidas na especificação)."""
    row = {
        "Seed": int(resumo["Seed"]),
        "Entregas": int(resumo["Entregas"]),
        "MMT_medio_min": float(resumo["MMT_med(min)"]),
        "MMT_P95_min": float(resumo["MMT_P95(min)"]),
        "SLA_ok_pct": float(resumo["SLA_ok(%)"]),
        "Fila_media": float(resumo["Q_fila_media"]),
        "Fila_max": int(resumo["Q_fila_max"]),
        "Frota_media": float(resumo["Frota_media"]),
        "Alugueis": int(resumo["Alugueis"]),
        "Devolucoes": int(resumo["Devolucoes"]),
        "Aluguel_drone_h": float(resumo["Aluguel_drone_h"]),
        "Decisoes_total": int(len(dec)),
        "Decisoes_sincronizadas": int(pred_sync["sync_ok"].sum()),
    }
    row.update(compare_peak_periods(dec))
    row.update(fleet_response_metrics(dec))
    return row


# ---------------------------------------------------------------------------
# 5) Gráfico de 3 painéis
# ---------------------------------------------------------------------------
def plot(series_by_seed: dict[int, pd.DataFrame], pred: pd.DataFrame,
         out_path: Path) -> None:
    """AD observado/previsto com picos, frota e fila, MMT e limite do SLA."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(13, 11), sharex=True)

    def mean_curve(col: str) -> np.ndarray:
        curves = [s[col].to_numpy(dtype=float) for s in series_by_seed.values()]
        n = min(len(c) for c in curves)
        return np.mean([c[:n] for c in curves], axis=0)

    t_h = mean_curve("Time(ms)") / 3_600_000.0

    # --- (1) AD observado x previsto, com picos previstos destacados ---
    ad_obs = mean_curve("AD_observado")
    ad_prev = mean_curve("AD_previsto")
    pico_prev = mean_curve("pico_previsto") >= 0.5
    limiar = float(pred["limiar_pico"].iloc[0])
    axes[0].plot(t_h, ad_obs, color="tab:blue", lw=1.3, label="AD observado (simulação QR-DQN)")
    axes[0].plot(t_h, ad_prev, color="tab:orange", lw=1.3, ls="--",
                 label="AD previsto (preditor estatístico)")
    axes[0].axhline(limiar, color="tab:red", ls=":", lw=1.5,
                    label=f"Limiar de pico (P20 = {limiar:,.0f} ms)")
    axes[0].fill_between(t_h, 0, 1, where=pico_prev, transform=axes[0].get_xaxis_transform(),
                         color="tab:red", alpha=0.12, step="mid",
                         label="Pico previsto (sinal externo)")
    axes[0].set_ylabel("AD (ms)")
    axes[0].set_title("QR-DQN × preditor de picos — média das seeds avaliadas")
    axes[0].legend(fontsize=8, ncol=2, loc="upper left")
    axes[0].grid(alpha=0.25)

    # --- (2) frota operacional e fila ---
    ax_f = axes[1]
    ax_f.plot(t_h, mean_curve("FrotaOp"), color="tab:green", lw=1.4,
              label="Frota operacional")
    ax_f.set_ylabel("Frota operacional", color="tab:green")
    ax_f.tick_params(axis="y", labelcolor="tab:green")
    ax_q = ax_f.twinx()
    ax_q.plot(t_h, mean_curve("Fila"), color="tab:purple", lw=1.2, alpha=0.85,
              label="Fila de pedidos")
    ax_q.set_ylabel("Fila (pedidos)", color="tab:purple")
    ax_q.tick_params(axis="y", labelcolor="tab:purple")
    ax_f.fill_between(t_h, 0, 1, where=pico_prev, transform=ax_f.get_xaxis_transform(),
                      color="tab:red", alpha=0.10, step="mid")
    h1, l1 = ax_f.get_legend_handles_labels()
    h2, l2 = ax_q.get_legend_handles_labels()
    ax_f.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left")
    ax_f.grid(alpha=0.25)
    ax_f.set_title("Resposta operacional: frota e fila")

    # --- (3) MMT e limite do SLA ---
    axes[2].plot(t_h, mean_curve("MMTEwma(min)"), color="tab:blue", lw=1.4,
                 label="MMT (EWMA, min)")
    axes[2].axhline(SLA_MIN, color="tab:red", ls=":", lw=1.4, label=f"SLA ({SLA_MIN:.0f} min)")
    axes[2].fill_between(t_h, 0, 1, where=pico_prev, transform=axes[2].get_xaxis_transform(),
                         color="tab:red", alpha=0.10, step="mid")
    axes[2].set_ylabel("MMT (min)")
    axes[2].set_xlabel("Tempo de simulação (h)")
    axes[2].legend(fontsize=8, loc="upper left")
    axes[2].grid(alpha=0.25)
    axes[2].set_title("Qualidade de serviço: MMT e limite do SLA")

    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    print(f">> Gráfico salvo em {out_path}")


# ---------------------------------------------------------------------------
# 6) README
# ---------------------------------------------------------------------------
def write_readme(path: Path, model_path: Path, resumo: pd.DataFrame,
                 linhas_por_seed: pd.DataFrame, seeds: list[int]) -> None:
    """Documenta o escopo, as limitações e os números encontrados."""
    agg = resumo.iloc[-1]

    def f(col, spec=".2f"):
        v = agg.get(col, float("nan"))
        try:
            return format(float(v), spec) if v == v else "n/d"
        except (TypeError, ValueError):
            return str(v)

    texto = f"""# QR-DQN avaliado com o preditor de picos (sinal externo)

## O que foi feito

- O **QR-DQN já tinha sido treinado** antes deste experimento (checkpoint
  `{model_path.relative_to(HERE.parent)}`). **Nenhum novo treinamento** foi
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
- O cenário é o do ambiente emulado do Gymnasium, com as seeds {seeds}; os
  números valem para este lote, não como desempenho geral da política.

## Arquivos gerados

| Arquivo | Conteúdo |
|---|---|
| `resultados_qrdqn_preditor.csv` | uma linha por decisão: tempo, AD observado/previsto, limiar, `pico_previsto`, fila, MMT, ação do QR-DQN, frota operacional, drones alugados |
| `resumo_qrdqn_preditor.csv` | resumo por seed + linha agregada (MMT, SLA, fila, frota, aluguel, decisões em/fora de pico, resposta de frota) |
| `grafico_qrdqn_preditor.png` | (1) AD observado × previsto com picos; (2) frota e fila; (3) MMT × SLA |
| `README.md` | este documento |

## Principais números (agregado das {len(seeds)} seeds)

| Métrica | Valor |
|---|---|
| MMT médio | {f('MMT_medio_min')} min |
| MMT P95 | {f('MMT_P95_min')} min |
| SLA (≤ {SLA_MIN:.0f} min) | {f('SLA_ok_pct')} % |
| Fila média | {f('Fila_media')} |
| Frota média | {f('Frota_media')} |
| Aluguéis de drones | {f('Alugueis', '.1f')} por seed / {f('Aluguel_drone_h')} drone·h |
| Decisões em pico previsto | {f('Decisoes_pico_previsto', '.0f')} |
| Decisões fora de pico previsto | {f('Decisoes_fora_pico', '.0f')} |
| Frota média em pico / fora | {f('Frota_media_pico')} / {f('Frota_media_fora')} |
| Fila média em pico / fora | {f('Fila_media_pico')} / {f('Fila_media_fora')} |
| Δ frota médio no passo seguinte ao pico previsto | {f('Variacao_frota_media_proximo_passo', '+.2f')} drones |
| Δ frota médio em 20 min após pico previsto | {f('Variacao_frota_media_4passos', '+.2f')} drones |
| Tempo médio até aumento de frota (episódios de pico) | {f('Tempo_medio_ate_aumento_min')} min |
| Episódios de pico com aumento de frota em até 60 min | {f('Aumentos_frota_apos_pico', '.0f')} de {f('Episodios_pico_previsto', '.0f')} |

### Por seed

{linhas_por_seed.to_string(index=False)}

## Reprodução

```bash
python3 rl/preditor_picos.py
python3 rl/evaluate_qrdqn_com_preditor.py \\
  --algo qrdqn --model rl/modelos/qrdqn_drone_fleet_v2.zip \\
  --seeds {(' '.join(str(s) for s in seeds))} \\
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
  ({f('Frota_media_pico')} vs {f('Frota_media_fora')}), mas a variação média de
  frota no passo seguinte é {f('Variacao_frota_media_proximo_passo', '+.2f')}:
  o QR-DQN já opera com frota alta nesses períodos e, na média, enxuga drones
  antes de voltar a crescer (o primeiro aumento ocorre ~
  {f('Tempo_medio_ate_aumento_min')} min após o início do pico previsto). Isso
  é coerência temporal, não uso consciente do sinal pelo agente.
"""
    path.write_text(texto, encoding="utf-8")
    print(f">> README salvo em {path}")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(
        description="Avaliação QR-DQN com o preditor de picos como sinal externo")
    ap.add_argument("--algo", default="qrdqn", choices=["qrdqn"],
                    help="mantido por compatibilidade com o comando documentado")
    ap.add_argument("--model", type=Path, default=None,
                    help=f"checkpoint QR-DQN (padrão: {MODELO_PADRAO})")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5],
                    help="mesmas seeds usadas na avaliação do projeto")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR_PADRAO)
    args = ap.parse_args()

    out_dir: Path = args.out_dir if args.out_dir.is_absolute() else (Path.cwd() / args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("== QR-DQN × preditor de picos ==")
    print("1) Carregando checkpoint QR-DQN existente (sem treinar):")
    model_path = resolve_model(args.model or MODELO_PADRAO)
    model = load_qrdqn(model_path)

    print("2) Carregando o sinal do preditor:")
    pred = load_predictions()

    P = load_params()
    series_by_seed: dict[int, pd.DataFrame] = {}
    linhas: list[dict] = []
    decisoes_all: list[pd.DataFrame] = []

    print("3) Executando os cenários do avaliador atual:")
    for seed in args.seeds:
        resumo, serie, dec = run_seed(model, P, seed)
        dec = sync_predictions(dec, pred)
        dec = dec.rename(columns={
            "AD_obs_preditor": "AD_observado_preditor",
            "AD_suavizado_preditor": "AD_suavizado",
            "AD_previsto_preditor": "AD_previsto",
            "Fila_preditor": "QueueSize_preditor",
            "MMT_preditor_min": "MMT_minutos_preditor",
            "pico_observado_preditor": "pico_observado",
        })
        decisoes_all.append(dec)
        # A série do avaliador recebe as colunas do preditor (mesmo índice) para
        # que o gráfico de 3 painéis use exatamente o sinal sincronizado.
        serie = serie.copy()
        for col in ("AD_observado", "AD_previsto", "AD_suavizado", "pico_previsto"):
            serie[col] = dec[col].to_numpy()
        series_by_seed[seed] = serie
        linha = build_summary(resumo, dec, dec)
        linhas.append(linha)
        print(f"   seed {seed}: MMT={linha['MMT_medio_min']:.1f}min "
              f"SLA={linha['SLA_ok_pct']:.1f}% frota={linha['Frota_media']:.1f} | "
              f"decisões em pico previsto={linha['Decisoes_pico_previsto']}/"
              f"{linha['Decisoes_total']}")

    # --- CSV por decisão ---
    dec_cols = ["Seed", "Time(ms)", "AD_observado", "AD_suavizado", "AD_previsto",
                "limiar_pico", "pico_previsto", "pico_observado", "Fila",
                "MMT_min", "Acao", "Delta_frota_acao", "Frota_operacional",
                "Drones_alugados", "Frota_pos", "QueueSize_preditor",
                "MMT_minutos_preditor", "AD_observado_preditor", "sync_dt_ms",
                "sync_ok"]
    res_dec = pd.concat(decisoes_all, ignore_index=True)
    res_dec = res_dec[[c for c in dec_cols if c in res_dec.columns]]
    res_dec.to_csv(out_dir / "resultados_qrdqn_preditor.csv", sep=";", decimal=".",
                   index=False)
    print(f">> Decisões por passo salvas em {out_dir / 'resultados_qrdqn_preditor.csv'} "
          f"({len(res_dec)} linhas)")

    # --- resumo por seed + agregado ---
    df_seed = pd.DataFrame(linhas)
    agg = {"Seed": "Todas"}
    for col in df_seed.columns:
        if col == "Seed":
            continue
        agg[col] = df_seed[col].astype(float).mean()
    resumo = pd.concat([df_seed, pd.DataFrame([agg])], ignore_index=True)
    resumo.to_csv(out_dir / "resumo_qrdqn_preditor.csv", sep=";", decimal=".",
                  index=False)
    print(f">> Resumo salvo em {out_dir / 'resumo_qrdqn_preditor.csv'}")

    plot(series_by_seed, pred, out_dir / "grafico_qrdqn_preditor.png")
    cols_readme = ["Seed", "MMT_medio_min", "MMT_P95_min", "SLA_ok_pct",
                   "Fila_media", "Frota_media", "Decisoes_pico_previsto",
                   "Variacao_frota_media_proximo_passo",
                   "Tempo_medio_ate_aumento_min"]
    tabela = df_seed[[c for c in cols_readme if c in df_seed.columns]].round(2)
    write_readme(out_dir / "README.md", model_path, resumo, tabela, list(args.seeds))

    print("\n== Resumo agregado ==")
    for col in ("MMT_medio_min", "MMT_P95_min", "SLA_ok_pct", "Fila_media",
                "Frota_media", "Alugueis", "Decisoes_pico_previsto",
                "Decisoes_fora_pico", "Variacao_frota_media_proximo_passo",
                "Tempo_medio_ate_aumento_min"):
        print(f"   {col}: {agg[col]:.3f}")
    print(f"\n>> Resultados em {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
