# -*- coding: utf-8 -*-
"""
Políticas de comparação do experimento "sem DT".

O ponto central do experimento é **não** depender do gêmeo digital para
decidir, e ao mesmo tempo não comparar contra um espantalho. Por isso há três
famílias:

1. **Sem modelo, sem aprendizado** — o que um operador faria:
   - ``Estatico<N>``: frota fixa (referência do projeto: 60).
   - ``Reativa``: controlador proporcional em fila e MMT, com histerese e
     sintonia por grade. Tem uma variante que devolve ociosos quando a fila
     zera (a mesma regra que o DT usa) — assim é possível separar "a regra do
     DT" de "o oráculo do DT".
2. **Oráculo do projeto (referência)** — ``BinarySearchDT``, que é a busca
   binária sobre a SPN estacionária. Duas versões:
   - ``DT``: usa a fórmula cíclica do ``config.properties`` (a premissa
   original) para estimar a demanda;
   - ``DT_informado``: recebe o AD verdadeiro do regime a cada decisão. A
     diferença entre os dois isola **modelo de demanda** de **estrutura de
     controle** — é a análise que mostra se o valor do DT vem da SPN ou apenas
     da regra de fila.
3. **Aprendizado sem DT** — qualquer agente do projeto rodando em ``obs v4``
   (28 dims, sem recomendação do DT). Carregado por :class:`PoliticaAgente`.

Além disso, o módulo traz dois utilitários de protocolo:

- :func:`oraculo_frota_fixa` — melhor frota **fixa** por regime (definida por
  simulação exaustiva, não por SPN). É o limite superior honesto e a base do
  *regret*;
- :func:`sintonizar_reativa` — sintonia da reativa **apenas nas seeds de
  treino**, para que a comparação no teste seja limpa.
"""
from __future__ import annotations

import itertools
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

_DIR = Path(__file__).resolve().parent
_RAIZ_RL = _DIR.parent
for _p in (str(_RAIZ_RL), str(_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dt_baseline import BinarySearchDT  # noqa: E402
from ambiente import AmbienteRegime  # noqa: E402
from motor import agregar, rodar_politica  # noqa: E402
from regimes import RegimeDemanda  # noqa: E402

SLA_MIN = 80.0
META_SLA_PADRAO = 0.90      # meta de serviço declarada a priori (90% dentro do SLA)
META_MMT_PADRAO = 45.0      # meta de MMT médio (min)


# ------------------------------------------------------------------ base
class PoliticaBase:
    nome = "base"
    tipo = "alvo"          # "alvo" -> step_target ; "acao" -> step

    def resetar(self, env: AmbienteRegime) -> None:
        pass

    def decidir(self, env: AmbienteRegime, obs: np.ndarray) -> int:
        raise NotImplementedError


# --------------------------------------------------------------- estático
class Estatico(PoliticaBase):
    """Frota fixa em N drones (aplicada como alvo a cada passo)."""

    tipo = "alvo"

    def __init__(self, frota: int = 60):
        self.frota = int(frota)
        self.nome = f"Estatico{self.frota}"

    def decidir(self, env, obs) -> int:
        return self.frota


# ---------------------------------------------------------------- reativa
@dataclass
class ConfigReativa:
    """Parâmetros do controlador reativo (todos interpretáveis)."""

    frota_base: int = 60
    k_fila: float = 2.0          # drones por pedido acima do alvo de fila
    fila_alvo: float = 2.0
    k_mmt: float = 0.0           # ganho proporcional no excesso de MMT
    mmt_alvo_min: float = 40.0
    banda: float = 1.0           # histerese: ignora correções menores
    devolver_ociosos: bool = False
    reserva: int = 2

    def como_dict(self) -> dict:
        return self.__dict__.copy()

    def rotulo(self) -> str:
        ociosos = "sim" if self.devolver_ociosos else "nao"
        return (f"Reativa(base={self.frota_base},kf={self.k_fila},"
                f"fa={self.fila_alvo},km={self.k_mmt},oc={ociosos})")


class Reativa(PoliticaBase):
    """Controlador proporcional em fila e MMT, sem modelo e sem treino.

    Regra: ``alvo = base + k_fila*(fila - fila_alvo) + k_mmt*excesso_mmt*base``.
    Opcionalmente devolve ociosos acima da reserva quando a fila zera (a regra
    do DT). Histerese ``banda`` evita micro-alterações a cada 5 min.
    """

    tipo = "alvo"

    def __init__(self, cfg: ConfigReativa, nome: str | None = None):
        self.cfg = cfg
        self.nome = nome or cfg.rotulo()

    def decidir(self, env: AmbienteRegime, obs) -> int:
        cfg, core, P = self.cfg, env.core, env.P
        fila = len(core.queue)
        mmt_min = (env.mmt_ewma / 60_000.0) if env.n_delivered else cfg.mmt_alvo_min
        excesso_mmt = max(0.0, mmt_min / max(cfg.mmt_alvo_min, 1e-9) - 1.0)

        alvo = (cfg.frota_base
                + cfg.k_fila * (fila - cfg.fila_alvo)
                + cfg.k_mmt * excesso_mmt * cfg.frota_base)
        alvo = int(round(alvo))

        if cfg.devolver_ociosos and fila == 0:
            ociosos = core.counts[0]
            if ociosos > cfg.reserva:
                alvo = min(alvo, core.operational() - (ociosos - cfg.reserva))

        alvo = max(P.fleet_min, min(P.fleet_max, alvo))
        comprometida = core.committed()
        if abs(alvo - comprometida) < cfg.banda:
            return comprometida
        return alvo


# --------------------------------------------------------------------- DT
class PoliticaDT(PoliticaBase):
    """Busca binária sobre a SPN estacionária (o oráculo do projeto).

    ``informado=False`` reproduz o controlador como está no projeto: estima a
    demanda com a fórmula cíclica interna. ``informado=True`` recebe o AD real
    do regime a cada decisão — é o "DT com o modelo de demanda correto".
    """

    tipo = "alvo"

    def __init__(self, informado: bool = False,
                 target_mmt_min: float | None = None):
        self.informado = bool(informado)
        self.target_mmt_min = target_mmt_min
        base = "DT_informado" if self.informado else "DT"
        self.nome = base if target_mmt_min is None else f"{base}@{target_mmt_min:g}min"
        self.dt: BinarySearchDT | None = None

    def resetar(self, env: AmbienteRegime) -> None:
        # A meta de MMT do DT é parte da sua premissa (o projeto usa 40 min, que
        # é menor que o próprio tempo de serviço — ver discussão no README).
        params = env.P
        if self.target_mmt_min is not None:
            from dataclasses import replace
            params = replace(env.P, target_mmt_ms=self.target_mmt_min * 60_000.0)
        self.dt = BinarySearchDT(params)
        self.dt.observe(0.0)
        self._ultimo_t = None

    def decidir(self, env: AmbienteRegime, obs) -> int:
        core = env.core
        t = core.proc_t
        if self.dt is None:
            self.resetar(env)
        if self._ultimo_t != t:
            ad = core.ad_of(t) if self.informado else None
            self.dt.observe(t, ad_ms=ad)
            self._ultimo_t = t
        return int(self.dt.decide(core, t))


# ----------------------------------------------------------------- agente
class PoliticaAgente(PoliticaBase):
    """Agente treinado (SB3) rodando no ambiente — normalmente em obs v4."""

    tipo = "acao"

    def __init__(self, caminho_modelo: str | Path, nome: str,
                 algo: str = "dqn", obs_version: str = "v4"):
        self.caminho = Path(caminho_modelo)
        self.nome = nome
        self.algo = algo
        self.obs_version = obs_version
        self.modelo = _carregar_modelo(self.caminho, self.algo)

    def decidir(self, env: AmbienteRegime, obs) -> int:
        acao, _ = self.modelo.predict(obs, deterministic=True)
        return int(acao)


def _carregar_modelo(caminho: Path, algo: str):
    """Carrega DQN/QR-DQN/PPO de forma preguiçosa (import só quando usado)."""
    algo = algo.lower()
    if algo == "dqn":
        from stable_baselines3 import DQN
        return DQN.load(str(caminho), device="cpu")
    if algo == "ppo":
        from stable_baselines3 import PPO
        return PPO.load(str(caminho), device="cpu")
    if algo == "qrdqn":
        from sb3_contrib import QRDQN
        return QRDQN.load(str(caminho), device="cpu")
    raise ValueError(f"algoritmo não suportado: {algo!r}")


# ------------------------------------------------------------ utilidades
def _resumo_media(linhas: list[dict]) -> dict:
    """Média simples das métricas de uma política em (regime, seeds)."""
    campos = ("SLA_pct", "MMT_medio_min", "MMT_P95_min", "Frota_media",
              "Fila_media", "Aluguel_drone_h", "Critico_SLA_pct")
    out = {"n": len(linhas)}
    for c in campos:
        vals = [r[c] for r in linhas if isinstance(r.get(c), (int, float))
                and not (isinstance(r[c], float) and math.isnan(r[c]))]
        out[c] = float(np.mean(vals)) if vals else float("nan")
    return out


def oraculo_frota_fixa(P, regimes: Iterable[RegimeDemanda], seeds: Iterable[int],
                       grade: Iterable[int] = tuple(range(30, 105, 5)),
                       meta_sla: float = META_SLA_PADRAO,
                       obs_version: str = "v4",
                       verboso: bool = True) -> tuple[list[dict], list[dict]]:
    """Melhor frota **fixa** por regime, escolhida por simulação.

    Critério declarado: entre as frotas que atingem ``meta_sla`` de SLA médio,
    escolhe a **menor**; se nenhuma atingir, escolhe a de maior SLA e, no
    empate, a menor frota. Devolve (todas as linhas, escolhidas).
    """
    seeds = list(seeds)
    todos: list[dict] = []
    escolhidos: list[dict] = []
    for regime in regimes:
        linhas_regime: list[dict] = []
        for frota in grade:
            pol = Estatico(frota)
            res = rodar_politica(pol, P, [regime], seeds, obs_version=obs_version)
            linhas = [r.resumo for r in res]
            m = _resumo_media(linhas)
            linha = {"Regime": regime.nome, "Frota_fixa": frota, **m}
            todos.append(linha)
            linhas_regime.append(linha)
        viaveis = [l for l in linhas_regime if l["SLA_pct"] >= 100 * meta_sla]
        if viaveis:
            melhor = min(viaveis, key=lambda l: (l["Frota_media"], -l["SLA_pct"]))
            criterio = "menor frota com SLA >= meta"
        else:
            melhor = max(linhas_regime, key=lambda l: (l["SLA_pct"], -l["Frota_media"]))
            criterio = "nenhuma frota atingiu a meta; maior SLA"
        escolhidos.append({**melhor, "Criterio": criterio})
        if verboso:
            print(f"  oráculo {regime.nome:12s} frota={melhor['Frota_fixa']:3d} "
                  f"SLA={melhor['SLA_pct']:5.1f}% MMT={melhor['MMT_medio_min']:5.2f} "
                  f"({criterio})")
    return todos, escolhidos


def grade_reativa(padrao: bool = True) -> list[ConfigReativa]:
    """Grade de sintonia da reativa (48 configurações por padrão)."""
    if not padrao:
        return [ConfigReativa()]
    return [
        ConfigReativa(frota_base=base, k_fila=kf, fila_alvo=fa, k_mmt=km,
                      devolver_ociosos=oc)
        for base, kf, fa, km, oc in itertools.product(
            (55, 60), (1.0, 2.0, 4.0), (0.0, 3.0), (0.0, 2.0), (False, True))
    ]


def sintonizar_reativa(P, regimes: Iterable[RegimeDemanda],
                       seeds: Iterable[int],
                       grade: list[ConfigReativa] | None = None,
                       meta_sla: float = META_SLA_PADRAO,
                       meta_mmt: float = META_MMT_PADRAO,
                       obs_version: str = "v4",
                       verboso: bool = True) -> tuple[list[dict], ConfigReativa]:
    """Escolhe a configuração reativa **usando apenas as seeds de treino**.

    Critério: menor frota média entre as que atingem ``SLA >= meta_sla`` e
    ``MMT <= meta_mmt``; se nenhuma atingir, a de maior SLA. O relatório guarda
    a grade inteira para auditoria.
    """
    seeds = list(seeds)
    grade = grade or grade_reativa()
    linhas: list[dict] = []
    for cfg in grade:
        pol = Reativa(cfg)
        res = rodar_politica(pol, P, regimes, seeds, obs_version=obs_version)
        m = _resumo_media([r.resumo for r in res])
        linhas.append({"Config": cfg.rotulo(), **cfg.como_dict(), **m})
    viaveis = [l for l in linhas
               if l["SLA_pct"] >= 100 * meta_sla and l["MMT_medio_min"] <= meta_mmt]
    if viaveis:
        melhor = min(viaveis, key=lambda l: (l["Frota_media"], -l["SLA_pct"]))
        criterio = f"menor frota com SLA>={100*meta_sla:.0f}% e MMT<={meta_mmt:.0f}min"
    else:
        melhor = max(linhas, key=lambda l: (l["SLA_pct"], -l["Frota_media"]))
        criterio = "nenhuma config atingiu as metas; maior SLA"
    if verboso:
        print(f"  reativa sintonizada: {melhor['Config']} -> "
              f"SLA={melhor['SLA_pct']:.1f}% MMT={melhor['MMT_medio_min']:.2f} "
              f"frota={melhor['Frota_media']:.1f} ({criterio})")
    campos_cfg = list(ConfigReativa().__dict__.keys())
    cfg_escolhida = ConfigReativa(**{k: melhor[k] for k in campos_cfg})
    return [{**l, "Escolhida": int(l is melhor), "Criterio": criterio}
            for l in linhas], cfg_escolhida


def carregar_politicas_do_resumo(resumos: list[dict]) -> list[dict]:
    """Agrega uma lista de resumos por política (atalho para relatórios)."""
    return agregar(resumos, por=("Politica",))
