# -*- coding: utf-8 -*-
"""
Treino dos agentes do experimento "sem DT".

Treina DQN (padrão) ou QR-DQN sobre :class:`ambiente.AmbienteRegime`, com duas
escolhas de protocolo que são o coração do experimento:

1. **Observação sem DT** — ``--obs-version v4`` (28 dims). Para a ablação, use
   ``v3`` (30 dims, com a recomendação do DT) ou ``v2`` (11 dims, estado do
   projeto original). Comparar v3 e v4 na mesma seed mostra se o agente precisa
   "espiar" o oráculo.
2. **Treino multi-regime** — ``--regimes-treino`` sorteia um regime por
   episódio (ciclo balanceado). O padrão é treinar em ``estacionario`` e
   ``patamares`` e **testar** em ``markov`` e ``choque``, que o agente nunca
   viu. É a medida de generalização que um oráculo estacionário não tem como
   oferecer.

Hiperparâmetros: idênticos a ``train_rl.py`` (mesma rede 128×128, mesmo
buffer, mesmo decaimento de exploração), para que a diferença observada seja
do desenho do experimento, não de ajuste fino.

Uso (a partir de ``rl/``):

    python3 sem_dt/treinar.py --obs-version v4 \
        --reward-profile servico --timesteps 200000 --seeds 42 43 44 45 46
    python3 sem_dt/treinar.py --obs-version v3 \
        --timesteps 200000 --seeds 42 43 \
        --out-dir sem_dt/modelos/ablacao

Saídas por seed:
    <out-dir>/dqn_sem_dt_<obs>_seed<seed><sufixo>.zip (melhor checkpoint)
    <out-dir>/log_<algo>_<obs>_seed<seed><sufixo>/    (curvas de treino/validação)
    <out-dir>/config_<algo>_<obs>_seed<seed><sufixo>.json

O sufixo do perfil é omitido para ``legacy``; outros perfis recebem um hash
dos pesos para que execuções diferentes não sobrescrevam seus checkpoints.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import time
from dataclasses import asdict
from pathlib import Path

from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor

_DIR = Path(__file__).resolve().parent
_RAIZ_RL = _DIR.parent
for _p in (str(_RAIZ_RL), str(_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ambiente import AmbienteRegime  # noqa: E402
from drone_fleet_env import (  # noqa: E402
    RewardProfile, load_params, load_reward_profile,
)
from regimes import criar_regime  # noqa: E402


def _reward_suffix(profile: RewardProfile | None) -> str:
    """Identifica saídas pela configuração, sem sobrescrever outro perfil."""
    if profile is None:
        return ""
    name = re.sub(r"[^a-zA-Z0-9_-]+", "-", profile.name).strip("-_") or "custom"
    digest = hashlib.sha256(
        json.dumps(asdict(profile), sort_keys=True).encode("utf-8")
    ).hexdigest()[:8]
    return f"_reward-{name[:24]}-{digest}"


def construir_modelo(algo: str, env, seed: int):
    """Mesma configuração de ``rl/train_rl.py`` (comparabilidade)."""
    if algo == "dqn":
        return DQN(
            "MlpPolicy", env,
            learning_rate=3e-4,
            buffer_size=100_000,
            batch_size=128,
            learning_starts=10_000,
            train_freq=4,
            gradient_steps=1,
            target_update_interval=2_000,
            exploration_fraction=0.35,
            exploration_final_eps=0.05,
            gamma=0.995,
            policy_kwargs={"net_arch": [128, 128]},
            verbose=1,
            seed=seed,
        )
    if algo == "qrdqn":
        try:
            from sb3_contrib import QRDQN
        except ImportError as exc:  # pragma: no cover
            raise SystemExit("QR-DQN requer sb3-contrib "
                             "(pip install -r rl/requirements.txt)") from exc
        return QRDQN(
            "MlpPolicy", env,
            learning_rate=3e-4,
            buffer_size=100_000,
            batch_size=128,
            learning_starts=10_000,
            train_freq=4,
            gradient_steps=1,
            target_update_interval=2_000,
            exploration_fraction=0.35,
            exploration_initial_eps=1.0,
            exploration_final_eps=0.05,
            gamma=0.995,
            policy_kwargs={"net_arch": [128, 128], "n_quantiles": 50},
            verbose=1,
            seed=seed,
        )
    raise ValueError(f"algoritmo não suportado: {algo!r}")


def treinar_um(seed: int, args, out_dir: Path) -> dict:
    """Treina um agente e devolve os metadados gravados em JSON."""
    reward_profile = args.reward_profile_config
    reward_suffix = _reward_suffix(reward_profile)
    P = load_params()
    P_treino = load_params()
    regimes_treino = [criar_regime(n, params=P_treino, seed=seed)
                      for n in args.regimes_treino]
    env = Monitor(AmbienteRegime(P_treino, seed=seed,
                                 regime_pool=regimes_treino,
                                 obs_version=args.obs_version,
                                 reward_profile=reward_profile))

    val_seed = seed + 100_000  # seed de validação fora do conjunto de teste
    P_val = load_params()
    regimes_val = [criar_regime(n, params=P_val, seed=seed)
                   for n in args.regimes_validacao]
    eval_env = Monitor(AmbienteRegime(P_val, seed=val_seed,
                                      regime_pool=regimes_val,
                                      obs_version=args.obs_version,
                                      reward_profile=reward_profile))

    log_dir = out_dir / (
        f"log_{args.algo}_{args.obs_version}_seed{seed}{reward_suffix}"
    )
    log_dir.mkdir(parents=True, exist_ok=True)
    callback = EvalCallback(
        eval_env,
        best_model_save_path=str(log_dir),
        log_path=str(log_dir),
        eval_freq=max(1, args.eval_freq),
        n_eval_episodes=args.eval_episodes,
        deterministic=True,
        render=False,
        verbose=1,
    )

    modelo = construir_modelo(args.algo, env, seed)
    t0 = time.perf_counter()
    modelo.learn(total_timesteps=args.timesteps, callback=callback, progress_bar=False)
    duracao = time.perf_counter() - t0

    nome = f"{args.algo}_sem_dt_{args.obs_version}_seed{seed}{reward_suffix}"
    ultimo = out_dir / f"{nome}_last.zip"
    modelo.save(ultimo)
    melhor = out_dir / f"{nome}.zip"
    best = log_dir / "best_model.zip"
    if best.exists():
        shutil.copyfile(best, melhor)
    else:  # sem validação disponível, o último checkpoint é o resultado
        shutil.copyfile(ultimo, melhor)

    meta = {
        "algo": args.algo,
        "obs_version": args.obs_version,
        "obs_dim": 28 if args.obs_version == "v4" else (30 if args.obs_version == "v3" else 11),
        "seed_treino": seed,
        "seed_validacao": val_seed,
        "timesteps": args.timesteps,
        "regimes_treino": list(args.regimes_treino),
        "regimes_validacao": list(args.regimes_validacao),
        "reward_profile": (reward_profile.name if reward_profile else "legacy"),
        "reward_profile_config": (asdict(reward_profile) if reward_profile else None),
        "fleet_min": P.fleet_min,
        "fleet_max": P.fleet_max,
        "modelo": str(melhor),
        "ultimo_checkpoint": str(ultimo),
        "duracao_treino_s": round(duracao, 1),
        "observacao": ("v4 não tem recomendação do DT na observação; "
                       "v3 tem. Comparar as duas versões é a ablação."),
    }
    (out_dir /
     f"config_{args.algo}_{args.obs_version}_seed{seed}{reward_suffix}.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f">> {args.algo} {args.obs_version} seed={seed} treinado em "
          f"{duracao:.0f}s → {melhor}")
    return meta


def main():
    ap = argparse.ArgumentParser(description="Treina agente sem DT (DQN/QR-DQN)")
    ap.add_argument("--algo", choices=["dqn", "qrdqn"], default="dqn")
    ap.add_argument("--obs-version", choices=["v2", "v3", "v4"], default="v4")
    ap.add_argument("--timesteps", type=int, default=200_000)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--regimes-treino", nargs="+", default=["estacionario", "patamares"])
    ap.add_argument("--regimes-validacao", nargs="+",
                    default=["estacionario", "patamares", "markov", "choque"])
    ap.add_argument("--eval-freq", type=int, default=10_000)
    ap.add_argument("--eval-episodes", type=int, default=4)
    ap.add_argument("--reward-profile", default="legacy",
                    help="legacy, servico, equilibrado, custo ou caminho para JSON de pesos")
    ap.add_argument("--out-dir", type=Path, default=_DIR / "modelos")
    args = ap.parse_args()
    try:
        args.reward_profile_config = (
            None if args.reward_profile.strip().lower() == "legacy"
            else load_reward_profile(args.reward_profile)
        )
    except (OSError, ValueError, TypeError) as exc:
        ap.error(f"perfil de recompensa inválido: {exc}")
    if args.eval_episodes < len(args.regimes_validacao):
        ap.error("--eval-episodes deve ser pelo menos o número de regimes de validação")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    metas = []
    for seed in args.seeds:
        metas.append(treinar_um(seed, args, args.out_dir))
    suffix = _reward_suffix(args.reward_profile_config)
    (args.out_dir /
     f"treino_{args.algo}_{args.obs_version}_resumo{suffix}.json").write_text(
        json.dumps(metas, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
