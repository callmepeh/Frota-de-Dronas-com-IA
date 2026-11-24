# -*- coding: utf-8 -*-
"""
Checagens de corretude do experimento "sem DT".

Este script não treina nada: ele roda rápido e responde "a implementação faz o
que o README diz que faz?". Qualquer falha sai com código 1.

Checagens
---------
1. **Dimensões de observação**: v2 = 11, v3 = 30, v4 = 28, iguais ao
   ``observation_space``.
2. **Ausência de DT em v4/v2**: após um episódio completo, ``env._dt is None``
   (nenhuma busca binária foi instanciada). Em v3 o DT é instanciado — é o
   esperado, pois é a versão usada na ablação.
3. **Fidelidade ao projeto**: com o regime ``estacionario``, o número de
   chegadas, entregas e o instante final são **idênticos** ao
   ``DroneFleetEnv`` original com a mesma seed. Isso prova que o regime não
   alterou a mecânica, e sim só a taxa de chegada.
4. **Binding do regime**: em instantes amostrados, ``env.core.ad_of(t)``
   devolve exatamente ``regime.ad_of(t)`` — inclusive na primeira chegada
   (que é agendada dentro do construtor do núcleo).
5. **Integridade da agenda**: segmentos contíguos, cobrindo o horizonte, sem
   sobreposição; janelas críticas dentro do horizonte.
6. **Reprodutibilidade**: duas construções com a mesma seed geram a mesma
   agenda; seeds diferentes geram agendas diferentes (markov).
7. **Coerência estatística da demanda**: o número de chegadas geradas fica
   próximo da integral ``∫ dt / AD(t)`` (tolerância de 15%), para cada regime.
8. **Diagnóstico do oráculo**: verifica se a etapa SPN+busca binária do DT é
   *ativa* ou *inerte*. Com a meta de MMT do projeto (40 min) menor que o
   tempo médio de serviço (~42 min), ``stationary_mmt(n) > meta`` para todo
   ``n`` e a busca binária sempre devolve ``fleet_max`` — ou seja, o
   comportamento do DT vem inteiramente da regra de devolução de ociosos. Não
   é falha; é um achado que o relatório precisa declarar.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

_DIR = Path(__file__).resolve().parent
_RAIZ_RL = _DIR.parent
for _p in (str(_RAIZ_RL), str(_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ambiente import AmbienteRegime  # noqa: E402
from drone_fleet_env import DroneFleetEnv, load_params  # noqa: E402
from dt_baseline import stationary_mmt  # noqa: E402
from motor import escrever_csv  # noqa: E402
from regimes import NOMES_REGIMES, criar_regime  # noqa: E402

SLA_MIN = 80.0


class Verificador:
    def __init__(self):
        self.resultados: list[dict] = []

    def checar(self, nome: str, condicao: bool, detalhe: str = "") -> bool:
        self.resultados.append({"Checagem": nome, "Resultado": "PASS" if condicao else "FAIL",
                                "Detalhe": detalhe})
        print(f"[{'PASS' if condicao else 'FALHA'}] {nome}: {detalhe}")
        return condicao

    def informar(self, nome: str, detalhe: str) -> None:
        """Registra um diagnóstico que não é critério de aprovação."""
        self.resultados.append({"Checagem": nome, "Resultado": "INFO",
                                "Detalhe": detalhe})
        print(f"[INFO] {nome}: {detalhe}")

    @property
    def falhou(self) -> bool:
        return any(r["Resultado"] == "FAIL" for r in self.resultados)


def _rodar(env, seed: int) -> dict:
    obs, info = env.reset(seed=seed)
    done = passos = 0
    while not done:
        obs, _r, term, trunc, info = env.step(3)  # ação 3 = manter frota
        passos += 1
        done = term or trunc
    return {
        "entregas": len(env.core.deliveries),
        "gerados": env.core.generated,
        "passos": passos,
        "t_final": env.core.proc_t,
        "obs_dim": int(env.observation_space.shape[0]),
        "dt_instanciado": env._dt is not None,
    }


def main() -> int:
    v = Verificador()
    P = load_params()
    seed = 1

    # 1-2. dimensões e ausência de DT
    esperado = {"v2": 11, "v3": 30, "v4": 28}
    for obs_v, dim in esperado.items():
        r = _rodar(AmbienteRegime(load_params(), seed=seed, regime="estacionario",
                                  obs_version=obs_v), seed)
        v.checar(f"dimensão obs {obs_v}", r["obs_dim"] == dim,
                 f"obs_dim={r['obs_dim']} (esperado {dim})")
        if obs_v in ("v2", "v4"):
            v.checar(f"sem DT na obs {obs_v}", not r["dt_instanciado"],
                     "BinarySearchDT não foi instanciado no episódio")
        else:
            v.checar("DT presente na obs v3 (ablação)", r["dt_instanciado"],
                     "BinarySearchDT instanciado, como esperado")

    # 3. fidelidade ao ambiente original
    base = _rodar(DroneFleetEnv(load_params(), seed=seed), seed)
    est = _rodar(AmbienteRegime(load_params(), seed=seed, regime="estacionario",
                                obs_version="v2"), seed)
    v.checar("fidelidade ao projeto (regime estacionario)",
             (base["entregas"], base["gerados"], base["t_final"]) ==
             (est["entregas"], est["gerados"], est["t_final"]),
             f"base={base['entregas']} entregas/{base['gerados']} chegadas; "
             f"regime={est['entregas']}/{est['gerados']}")

    # 4. binding do regime no núcleo
    for nome in NOMES_REGIMES:
        regime = criar_regime(nome, params=load_params(), seed=seed)
        env = AmbienteRegime(load_params(), seed=seed, regime=regime,
                             obs_version="v4")
        env.reset(seed=seed)
        ts = np.linspace(0, env.P.simulation_time_ms, 25)
        iguais = all(abs(env.core.ad_of(float(t)) - regime.ad_of(float(t))) < 1e-9
                     for t in ts)
        v.checar(f"binding do regime {nome}", iguais,
                 "core.ad_of == regime.ad_of em 25 instantes amostrados")

        # 5. integridade da agenda
        segs = regime.segmentos()
        contiguo = all(abs(a.t1 - b.t0) < 1e-6 for a, b in zip(segs, segs[1:]))
        cobre = abs(segs[0].t0) < 1e-6 and abs(segs[-1].t1 - regime.horizonte_ms) < 1e-6
        janelas_ok = all(0 <= a < b <= regime.horizonte_ms
                         for a, b in regime.janelas_criticas())
        v.checar(f"agenda do regime {nome}", contiguo and cobre and janelas_ok,
                 f"{len(segs)} segmentos, contíguo={contiguo}, cobre={cobre}, "
                 f"{len(regime.janelas_criticas())} janelas críticas")

        # 7. demanda realizada vs integral prevista
        previsto = sum(float(regime.ad_of(t)) ** -1 for t in
                       np.arange(0, regime.horizonte_ms, 1000.0)) * 1000.0
        obs, _ = env.reset(seed=seed)
        done = False
        while not done:
            obs, _r, term, trunc, _ = env.step(3)
            done = term or trunc
        gerados = env.core.generated
        erro = abs(gerados - previsto) / max(previsto, 1.0)
        v.checar(f"demanda realizada {nome}", erro <= 0.15,
                 f"gerados={gerados}, esperado≈{previsto:.0f} (erro {100*erro:.1f}%)")

    # 6. reprodutibilidade
    for nome in NOMES_REGIMES:
        a = criar_regime(nome, params=load_params(), seed=7)
        b = criar_regime(nome, params=load_params(), seed=7)
        iguais = [(s.t0, s.t1, s.ad_ms) for s in a.segmentos()] == \
                 [(s.t0, s.t1, s.ad_ms) for s in b.segmentos()]
        v.checar(f"reprodutibilidade {nome}", iguais,
                 "mesma seed → mesma agenda")
    m1 = criar_regime("markov", params=load_params(), seed=7)
    m2 = criar_regime("markov", params=load_params(), seed=8)
    v.checar("variabilidade do markov entre seeds",
             [s.ad_ms for s in m1.segmentos()] != [s.ad_ms for s in m2.segmentos()],
             "seeds diferentes → agendas diferentes")

    # 8. diagnóstico: a etapa SPN do DT é ativa?
    P_dt = load_params()
    ad_medio = 0.5 * (P_dt.ad_min + P_dt.ad_max)
    lam = 1.0 / ad_medio
    frotas_viaveis = [n for n in range(P_dt.fleet_min, P_dt.fleet_max + 1)
                      if stationary_mmt(n, lam) <= P_dt.target_mmt_ms]
    if frotas_viaveis:
        v.informar("diagnóstico: etapa SPN do DT",
                   f"meta={P_dt.target_mmt_ms/60000:.0f} min; menor frota viável="
                   f"{min(frotas_viaveis)} (serviço≈{stationary_mmt(10**6, lam)/60000:.1f} min)")
    else:
        v.informar(
            "diagnóstico: etapa SPN do DT",
            f"com a meta de {P_dt.target_mmt_ms/60000:.0f} min (menor que o tempo "
            f"médio de serviço ≈{stationary_mmt(10**6, lam)/60000:.1f} min), nenhuma "
            f"frota em [{P_dt.fleet_min},{P_dt.fleet_max}] é viável. A busca binária "
            f"devolve sempre fleet_max: o comportamento observável do DT vem da regra "
            f"de devolução de ociosos, não da SPN. Use a variante dt:<meta> para "
            f"reativar a etapa SPN.")

    # resultado final
    escrever_csv(v.resultados, _DIR / "resultados" / "verificacao.csv")
    total = len(v.resultados)
    falhas = sum(r["Resultado"] == "FAIL" for r in v.resultados)
    print(f"\n{total - falhas}/{total} checagens PASS"
          + ("" if not falhas else f" — {falhas} FALHA(S)"))
    return 0 if not v.falhou else 1


if __name__ == "__main__":
    raise SystemExit(main())
