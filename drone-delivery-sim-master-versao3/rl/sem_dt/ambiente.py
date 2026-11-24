# -*- coding: utf-8 -*-
"""
Ambiente do experimento "sem DT": ambiente existente + regime de demanda.

O que este módulo adiciona
--------------------------
`DroneFleetEnv` (em ``drone_fleet_env.py``) já é um MDP completo e validado
contra os registros do simulador Java. Em vez de reescrevê-lo, esta classe o
estende com duas coisas — e nada mais:

1. **Regime de demanda** (`regimes.py`). O núcleo de eventos discretos
   (`DroneSimCore`) passa a sortear as chegadas com ``regime.ad_of(t)`` em vez
   da fórmula cíclica do ``config.properties``. A mecânica de missão, recarga,
   aluguel, fila, SLA e recompensa fica intocada — o que muda é só a taxa de
   chegada ao longo do tempo. Isso mantém a comparabilidade com todos os
   resultados anteriores do projeto.

2. **Observação v4 (sem DT).** O estado ``v3`` do projeto tem 30 dimensões,
   duas das quais são a **recomendação corrente do Digital Twin** e o *gap*
   entre a frota atual e essa recomendação. Um agente que observa essas duas
   dimensões está, na prática, consultando o oráculo a cada decisão. A ``v4``
   é a ``v3`` **sem essas duas dimensões** (28 dims): mesma informação
   operacional, nenhum acesso ao DT.

Como o regime entra no núcleo
-----------------------------
`DroneFleetEnv.reset()` cria o núcleo com ``DroneSimCore(P, seed)``. Para que o
regime valha desde ``t = 0`` (inclusive para a primeira chegada, que é agendada
no construtor do núcleo), a subclasse troca temporariamente o nome global
``DroneSimCore`` do módulo ``drone_fleet_env`` por uma subclasse que só
sobrescreve ``ad_of``. A troca dura o tempo de uma chamada a ``reset()`` e é
desfeita em ``finally``. É deliberadamente local e reversível: nenhum arquivo
do projeto é alterado e experimentos antigos continuam idênticos.

Custo de auditoria
------------------
Em modo ``v4`` este ambiente **nunca** instancia ``BinarySearchDT``. A
``v3`` (com DT) é mantida apenas para a ablação, e é verificável:
``env._dt is None`` após uma execução completa em ``v4`` (checado em
``verificar.py``).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from gymnasium import spaces

# --- bootstrap de import: funciona rodando o script direto ou via `-m` ---
_DIR = Path(__file__).resolve().parent
_RAIZ_RL = _DIR.parent
for _p in (str(_RAIZ_RL), str(_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import drone_fleet_env  # noqa: E402
from drone_fleet_env import DroneFleetEnv, load_params  # noqa: E402
from regimes import RegimeDemanda, criar_regime  # noqa: E402

OBS_VERSIONS = ("v2", "v3", "v4")
DIMS_OBS = {"v2": 11, "v3": 30, "v4": 28}


class AmbienteRegime(DroneFleetEnv):
    """`DroneFleetEnv` + regime de demanda e observação opcionalmente sem DT.

    Parâmetros
    ----------
    regime : RegimeDemanda | str | None
        Regime fixo (objeto ou nome). ``None`` mantém a demanda do projeto.
    regime_pool : list[RegimeDemanda | str] | None
        Se informado, cada episódio usa o próximo regime da lista (ciclo
        balanceado, determinístico). Usado no treino para que a política veja
        vários formatos de demanda, e não um só.
    obs_version : 'v2' (11), 'v3' (30, com DT) ou 'v4' (28, sem DT).
    """

    def __init__(self, params=None, seed=None, regime=None, regime_pool=None,
                 obs_version: str = "v4", action_mode: str = "legacy",
                 reward_profile=None):
        if obs_version not in OBS_VERSIONS:
            raise ValueError(f"obs_version inválida: {obs_version!r} "
                             f"(opções: {OBS_VERSIONS})")
        # A base trata qualquer versão != 'v2' como 'v3' (30 dims); a v4 é
        # obtida removendo as duas últimas dimensões.
        super().__init__(params=params, seed=seed, obs_version=obs_version,
                         action_mode=action_mode, reward_profile=reward_profile)
        self.P = self.P or load_params()
        self.regime = (criar_regime(regime, params=self.P) if isinstance(regime, str)
                       else regime)
        self.regime_pool = ([criar_regime(r, params=self.P) if isinstance(r, str) else r
                             for r in regime_pool] if regime_pool else None)
        self._episodio = 0
        self.regime_episodio: RegimeDemanda | None = self.regime

        if self.obs_version == "v4":
            low = np.asarray(self.observation_space.low, dtype=np.float32)[:-2]
            high = np.asarray(self.observation_space.high, dtype=np.float32)[:-2]
            self.observation_space = spaces.Box(low=low.copy(), high=high.copy(),
                                                dtype=np.float32)

    # ------------------------------------------------------------- regime
    def _escolher_regime(self) -> RegimeDemanda | None:
        if not self.regime_pool:
            return self.regime
        k = self._episodio + (int(self.default_seed) if self.default_seed else 0)
        return self.regime_pool[k % len(self.regime_pool)]

    def reset(self, *, seed=None, options=None):
        self.regime_episodio = self._escolher_regime()
        self._episodio += 1
        regime = self.regime_episodio
        if regime is None:
            return super().reset(seed=seed, options=options)

        base_cls = drone_fleet_env.DroneSimCore

        class _CoreComRegime(base_cls):  # noqa: N801 - classe local efêmera
            def ad_of(self, t_ms: float, _regime=regime) -> float:
                return _regime.ad_of(t_ms)

        drone_fleet_env.DroneSimCore = _CoreComRegime
        try:
            return super().reset(seed=seed, options=options)
        finally:
            drone_fleet_env.DroneSimCore = base_cls

    # --------------------------------------------------------- observação
    def _build_obs(self) -> np.ndarray:
        obs = super()._build_obs()
        if self.obs_version != "v4":
            return obs
        # v4 = v3 sem (recomendação do DT, gap frota−DT)
        return obs[:-2].astype(np.float32)

    def _dt_recommendation(self) -> int:
        """Em v4 o DT não é consultado: devolve 0 sem instanciar o baseline.

        A base usa o valor apenas para preencher as duas últimas dimensões da
        v3, que são descartadas em v4. Garantir que nenhuma busca binária seja
        executada é o que permite medir o custo de decisão "sem DT" de forma
        honesta.
        """
        if self.obs_version == "v4":
            return 0
        return super()._dt_recommendation()

    # ----------------------------------------------------------- consultas
    def janelas_criticas(self) -> list[tuple[float, float]]:
        """Janelas de demanda alta do regime em uso no episódio."""
        return self.regime_episodio.janelas_criticas() if self.regime_episodio else []

    def limite_critico_ms(self) -> float | None:
        return (self.regime_episodio.limiar_critico_ms()
                if self.regime_episodio else None)

    def auditoria(self) -> dict:
        """Estado verificável do experimento (usado por ``verificar.py``)."""
        return {
            "obs_version": self.obs_version,
            "obs_dim": int(self.observation_space.shape[0]),
            "dt_instanciado": self._dt is not None,
            "dt_consultado_no_ultimo_passo": bool(self._last_dt_rec),
            "regime": (self.regime_episodio.nome if self.regime_episodio else None),
            "acao_modo": self.action_mode,
        }


if __name__ == "__main__":  # pragma: no cover - inspeção rápida
    import argparse

    ap = argparse.ArgumentParser(description="Um episódio com regime e obs v4")
    ap.add_argument("--regime", default="markov")
    ap.add_argument("--obs-version", default="v4", choices=OBS_VERSIONS)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    env = AmbienteRegime(seed=args.seed, regime=args.regime,
                         obs_version=args.obs_version)
    obs, info = env.reset(seed=args.seed)
    print("obs", obs.shape, "regime", env.regime_episodio.nome)
    done, passos, retorno = False, 0, 0.0
    while not done:
        obs, r, term, trunc, info = env.step(3)  # ação 3 = manter frota
        retorno += r
        passos += 1
        done = term or trunc
    print("passos", passos, "retorno", round(retorno, 2),
          "entregas", info["deliveries"], "auditoria", env.auditoria())
