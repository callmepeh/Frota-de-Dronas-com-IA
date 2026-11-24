# -*- coding: utf-8 -*-
"""
Motor de execução e métricas do experimento "sem DT".

Um episódio = 20 h de simulação com decisões a cada 5 min (240 passos),
exatamente como no projeto original. Aqui ficam:

- a interface :class:`Politica` (alvo de frota direto ou ação discreta do
  agente);
- :func:`rodar_episodio`, que executa uma política sob um regime de demanda e
  devolve um resumo + a série temporal;
- as métricas de **janela crítica**, que são o ponto do experimento: além das
  médias do episódio inteiro, medimos o comportamento nos trechos de demanda
  alta, porque é neles que a diferença entre controladores aparece.

Convenções de métrica
---------------------
- As entregas vêm de ``env.core.deliveries`` (fonte única de verdade), e não do
  acumulador do ``info`` — isso evita a duplicação do primeiro instante que o
  projeto documenta em ``rl_resultados/qrdqn_com_preditor/README.md``.
- ``MMT`` é o tempo de missão (espera na fila + voo), em minutos.
- ``SLA`` é a fração de entregas com MMT <= 80 min (``P.sla_mmt_ms``).
- ``Frota_media`` é a média ponderada no tempo (``I_fleet``), igual ao avaliador
  do projeto; ``Frota_max`` é o máximo instantâneo.
- ``Critico_*`` usa apenas entregas **concluídas dentro** das janelas de
  demanda alta do regime (``RegimeDemanda.janelas_criticas``).
- ``Resposta_reforco_min``: para cada janela crítica, minutos até a frota
  comprometida subir 2 drones acima do valor no início da janela; ``NaN`` se
  nunca subir. É a medida de "chegou tarde no pico".
"""
from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Protocol

import numpy as np

_DIR = Path(__file__).resolve().parent
_RAIZ_RL = _DIR.parent
for _p in (str(_RAIZ_RL), str(_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ambiente import AmbienteRegime  # noqa: E402
from regimes import RegimeDemanda  # noqa: E402

SLA_MIN = 80.0            # SLA de 80 min (mesma referência do projeto)
REFORCO_DRONES = 2        # "reforço" = +2 drones comprometidos na janela


# --------------------------------------------------------------------- API
class Politica(Protocol):
    """Contrato mínimo de uma política avaliável.

    ``tipo`` diz como a decisão é aplicada:
      - ``"alvo"``: ``env.step_target(valor)`` (frota alvo absoluta);
      - ``"acao"``: ``env.step(indice)`` (ação discreta do agente RL).
    """

    nome: str
    tipo: str

    def resetar(self, env: AmbienteRegime) -> None: ...

    def decidir(self, env: AmbienteRegime, obs: np.ndarray) -> int: ...


@dataclass
class ResultadoEpisodio:
    resumo: dict
    serie: list[dict] = field(default_factory=list)


def t_critico_95(n: int) -> float:
    """Valor crítico bilateral de 95% da t de Student (Cornish–Fisher)."""
    if n < 2:
        return float("nan")
    df = n - 1
    z = 1.959963984540054
    z2 = z * z
    return (z + (z ** 3 + z) / (4 * df)
            + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * df ** 2)
            + (3 * z ** 7 + 19 * z ** 5 + 17 * z ** 3 - 15 * z) / (384 * df ** 3))


# ------------------------------------------------------------- execução
def rodar_episodio(politica: Politica, P, regime: RegimeDemanda, seed: int,
                   obs_version: str = "v4", coletar_serie: bool = False,
                   max_passos: int | None = None) -> ResultadoEpisodio:
    """Executa um episódio completo e devolve resumo + série."""
    env = AmbienteRegime(P, seed=seed, regime=regime, obs_version=obs_version)
    obs, info = env.reset(seed=seed)
    politica.resetar(env)

    janelas = regime.janelas_criticas()
    limiar = regime.limiar_critico_ms()
    serie: list[dict] = []
    cpu_total = 0.0
    passos = 0
    done = False

    while not done:
        t0 = time.perf_counter()
        decisao = politica.decidir(env, obs)
        cpu_total += (time.perf_counter() - t0) * 1000.0

        if politica.tipo == "acao":
            obs, recompensa, term, trunc, info = env.step(int(decisao))
        else:
            obs, recompensa, term, trunc, info = env.step_target(int(decisao))

        passos += 1
        # A série é sempre acumulada (as métricas de fila e de resposta a pico
        # dependem dela); `coletar_serie` controla apenas se ela é devolvida.
        serie.append({
            "Time(ms)": info["t_ms"],
            "FrotaOp": info["fleet_op"],
            "Comprometida": info["committed"],
            "Fila": info["queue"],
            "MMTEwma(min)": round(info["mmt_ewma_min"], 3),
            "AD_ms": round(regime.ad_of(info["t_ms"]), 1),
            "Critico": int(regime.ad_of(info["t_ms"]) <= limiar),
            "Decisao": int(decisao),
            "Recompensa": round(recompensa, 4),
        })
        done = term or trunc
        if max_passos is not None and passos >= max_passos:
            break

    resumo = _resumo(env, regime, janelas, seed, cpu_total, passos,
                     politica.nome, serie)
    return ResultadoEpisodio(resumo=resumo,
                             serie=serie if coletar_serie else [])


def _stats_mmt(tempos_ms: Iterable[float]) -> dict:
    arr = np.array([m / 60_000.0 for m in tempos_ms], dtype=float)
    if arr.size == 0:
        return {"n": 0, "mmt_med": float("nan"), "mmt_mediano": float("nan"),
                "mmt_p95": float("nan"), "sla": float("nan")}
    return {
        "n": int(arr.size),
        "mmt_med": float(arr.mean()),
        "mmt_mediano": float(np.median(arr)),
        "mmt_p95": float(np.percentile(arr, 95)),
        "sla": float(np.mean(arr <= SLA_MIN)),
    }


def _resumo(env: AmbienteRegime, regime: RegimeDemanda,
            janelas: list[tuple[float, float]], seed: int,
            cpu_total_ms: float, passos: int, nome_politica: str,
            serie: list[dict]) -> dict:
    core, P = env.core, env.P
    info = env._info()
    dur_h = max(info["t_ms"] / 3_600_000.0, 1e-9)

    entregas = list(core.deliveries)
    geral = _stats_mmt(m for _, m in entregas)

    # --- janelas críticas: entregas concluídas dentro delas ---
    tempos_criticos: list[float] = []
    for t0, t1 in janelas:
        tempos_criticos.extend(m for t, m in entregas if t0 <= t < t1)
    critico = _stats_mmt(tempos_criticos)

    # --- resposta de frota em cada janela crítica ---
    reforcos: list[float] = []
    frota_inicio: list[float] = []
    if serie:
        for t0, t1 in janelas:
            dentro = [r for r in serie if t0 <= r["Time(ms)"] <= t1]
            if not dentro:
                continue
            base = dentro[0]["Comprometida"]
            frota_inicio.append(float(base))
            alvo = base + REFORCO_DRONES
            for r in dentro:
                if r["Comprometida"] >= alvo:
                    reforcos.append((r["Time(ms)"] - dentro[0]["Time(ms)"]) / 60_000.0)
                    break

    energia_wh = info["voo_wh"] + info["pouso_wh"]
    resumo = {
        "Politica": nome_politica,
        "Seed": int(seed),
        "Regime": regime.nome,
        "Entregas": len(entregas),
        "Gerados": info["generated"],
        "Dropados": info["dropped"],
        "MMT_medio_min": round(geral["mmt_med"], 3),
        "MMT_mediano_min": round(geral["mmt_mediano"], 3),
        "MMT_P95_min": round(geral["mmt_p95"], 3),
        "SLA_pct": round(100 * geral["sla"], 2),
        "Fila_media": round(float(np.mean([r["Fila"] for r in serie])), 3)
        if serie else float("nan"),
        "Fila_max": int(max((r["Fila"] for r in serie), default=0)),
        "Frota_media": round(info["fleet_tw"], 2),
        "Frota_max": int(max((r["Comprometida"] for r in serie), default=0)),
        "Aluguel_drone_h": round(info["rented_tw"] * dur_h, 1),
        "Energia_Wh": int(energia_wh),
        "Entregas_por_Wh": round(len(entregas) / energia_wh, 4) if energia_wh else float("nan"),
        "Alugueis": info["rentals"],
        "Devolucoes": info["returns"],
        "CPU_decisao_ms": round(cpu_total_ms / max(passos, 1), 4),
        # janela crítica
        "Critico_entregas": critico["n"],
        "Critico_SLA_pct": round(100 * critico["sla"], 2) if critico["n"] else float("nan"),
        "Critico_MMT_medio_min": round(critico["mmt_med"], 3) if critico["n"] else float("nan"),
        "Critico_P95_min": round(critico["mmt_p95"], 3) if critico["n"] else float("nan"),
        "Reforco_min_medio": round(float(np.mean(reforcos)), 2) if reforcos else float("nan"),
        "Janelas_criticas": len(janelas),
        "Janelas_com_reforco": len(reforcos),
        "Janelas_avaliadas": len(frota_inicio),
        "Frota_inicio_critico": round(float(np.mean(frota_inicio)), 2)
        if frota_inicio else float("nan"),
        "Passos": passos,
        # auditoria
        "Obs_version": env.obs_version,
        "DT_instanciado": bool(env._dt is not None),
        "Regime_seed": regime.seed,
    }
    return resumo


def rodar_politica(politica: Politica, P, regimes: Iterable[RegimeDemanda],
                   seeds: Iterable[int], obs_version: str = "v4",
                   coletar_serie: bool = False, verboso: bool = False
                   ) -> list[ResultadoEpisodio]:
    """Executa a política em todas as combinações (regime × seed)."""
    saida: list[ResultadoEpisodio] = []
    for regime in regimes:
        for seed in seeds:
            res = rodar_episodio(politica, P, regime, seed,
                                 obs_version=obs_version,
                                 coletar_serie=coletar_serie)
            res.resumo["Politica"] = politica.nome
            saida.append(res)
            if verboso:
                r = res.resumo
                print(f"  {politica.nome:22s} {regime.nome:12s} seed={seed:3d} "
                      f"MMT={r['MMT_medio_min']:.2f} SLA={r['SLA_pct']:.2f}% "
                      f"frota={r['Frota_media']:.1f}")
    return saida


# ---------------------------------------------------------- agregação
def agregar(linhas: list[dict], por: tuple[str, ...] = ("Politica", "Regime")) -> list[dict]:
    """Média, desvio e IC 95% das métricas por (política, regime)."""
    grupos: dict[tuple, list[dict]] = {}
    for r in linhas:
        grupos.setdefault(tuple(r[k] for k in por), []).append(r)

    metricas = ("MMT_medio_min", "MMT_P95_min", "SLA_pct", "Fila_media", "Fila_max",
                "Frota_media", "Frota_max", "Aluguel_drone_h", "Entregas",
                "Critico_SLA_pct", "Critico_MMT_medio_min", "Reforco_min_medio",
                "CPU_decisao_ms")
    out = []
    for chave, rs in grupos.items():
        base = dict(zip(por, chave))
        base["n_seeds"] = len(rs)
        for m in metricas:
            vals = np.array([r[m] for r in rs if r.get(m) is not None
                             and not (isinstance(r[m], float) and math.isnan(r[m]))],
                            dtype=float)
            if vals.size == 0:
                base[f"{m}_media"] = float("nan")
                base[f"{m}_ic95"] = float("nan")
                continue
            base[f"{m}_media"] = round(float(vals.mean()), 3)
            if vals.size > 1:
                meia = t_critico_95(vals.size) * float(vals.std(ddof=1)) / math.sqrt(vals.size)
                base[f"{m}_ic95"] = round(float(meia), 3)
            else:
                base[f"{m}_ic95"] = float("nan")
        out.append(base)
    return out


def escrever_csv(linhas: list[dict], caminho: str | Path, sep: str = ";") -> Path:
    """CSV com cabeçalho derivado das chaves (ordem de inserção)."""
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    if not linhas:
        caminho.write_text("", encoding="utf-8")
        return caminho
    colunas: list[str] = []
    for r in linhas:
        for k in r:
            if k not in colunas:
                colunas.append(k)
    with caminho.open("w", newline="", encoding="utf-8") as fh:
        import csv
        w = csv.DictWriter(fh, fieldnames=colunas, delimiter=sep, restval="")
        w.writeheader()
        for r in linhas:
            w.writerow({k: r.get(k, "") for k in colunas})
    return caminho
