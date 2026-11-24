# -*- coding: utf-8 -*-
"""
Regimes de demanda não estacionária para o experimento "sem DT".

Motivação
---------
O gêmeo digital (DT) do projeto resolve uma rede de Petri estocástica em
**regime estacionário** e aplica busca binária sobre a frota. A réplica em
`dt_baseline.BinarySearchDT` ainda reconstrói o AD a partir da fórmula cíclica
do `config.properties` (`upTime/highTime/downTime/lowTime`). Isso significa
que o oráculo carrega duas premissas fortes:

1. a taxa de chegada é a de um regime estacionário (ou de um ciclo conhecido);
2. a política ótima depende apenas dessa taxa.

Este módulo fornece geradores de demanda que **violam essas premissas de forma
controlada**, para que se possa medir o que acontece com o controlador quando a
premissa deixa de valer:

- ``estacionario``: exatamente o padrão cíclico do projeto (referência);
- ``patamares``: degraus longos sem rampa (mudança abrupta de nível);
- ``markov``: cadeia de Markov de 3 níveis, com permanência aleatória;
- ``choque``: ciclo do projeto + choque de demanda (surto) em horário fixo.

Interface
---------
Todo regime expõe ``ad_of(t_ms) -> float`` (tempo médio de interchegada em ms;
**AD menor = mais demanda**), exatamente como ``DroneSimCore.ad_of``. O ambiente
em `ambiente.py` liga o regime ao núcleo de simulação, de modo que o simulador
passa a sortear as chegadas com o AD do regime. Nada mais da mecânica muda.

Os regimes são **pré-computados** como uma sequência de segmentos constantes
(``[(t0, t1, ad, rótulo), ...]``). Isso tem três vantagens:

- ``ad_of`` é uma consulta determinística (busca binária), independente da
  ordem das chamadas — reproduzível entre execuções;
- a agenda pode ser exportada em CSV e desenhada;
- o mesmo objeto serve para calcular as janelas críticas usadas nas métricas.

O RNG do regime é independente dos streams de chegadas e de operações do
simulador (``seed + 7_000_003``), então mudar o regime não altera a sequência
de missões/recargas para uma mesma seed.
"""
from __future__ import annotations

import bisect
import csv
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Permite executar este arquivo a partir de qualquer diretório.
_RAIZ_RL = Path(__file__).resolve().parents[1]
if str(_RAIZ_RL) not in sys.path:
    sys.path.insert(0, str(_RAIZ_RL))

from drone_fleet_env import RLParams, load_params  # noqa: E402

HORA = 3_600_000.0
MINUTO = 60_000.0

#: Semente própria do regime (não colide com chegadas/operações do simulador).
OFFSET_SEED_REGIME = 7_000_003

#: Fração usada para definir o limiar de "janela crítica" a partir da faixa de
#: AD realizada pelo regime: limiar = mínimo + 0,25 * (máximo - mínimo).
#: Um AD abaixo do limiar significa demanda acima do primeiro quartil da faixa.
FRACAO_LIMIAR_CRITICO = 0.25

NOMES_REGIMES = ("estacionario", "patamares", "markov", "choque")


@dataclass(frozen=True)
class Segmento:
    """Trecho de demanda constante."""

    t0: float
    t1: float
    ad_ms: float
    rotulo: str

    @property
    def duracao_ms(self) -> float:
        return self.t1 - self.t0


class RegimeDemanda:
    """Base de um regime: agenda de segmentos + consulta causal de AD.

    Subclasses implementam :meth:`_construir_segmentos`. A agenda cobre o
    horizonte da simulação; ``ad_of`` para tempos além do horizonte repete o
    último valor (e registra isso em ``ad_of_extrapolado``), nunca consulta o
    futuro.
    """

    nome: str = "base"
    descricao: str = ""

    def __init__(self, params: RLParams | None = None, seed: int = 0,
                 horizonte_ms: float | None = None):
        self.P = params or load_params()
        self.seed = int(seed)
        self.horizonte_ms = float(horizonte_ms if horizonte_ms is not None
                                  else self.P.simulation_time_ms)
        self.rng = np.random.default_rng(self.seed + OFFSET_SEED_REGIME)
        self._segmentos: list[Segmento] = []
        self._inicios: list[float] = []
        self._construir_segmentos()
        self._inicios = [s.t0 for s in self._segmentos]
        self.ad_of_extrapolado = 0

    # ------------------------------------------------------------------ API
    def _construir_segmentos(self) -> None:  # pragma: no cover - abstrato
        raise NotImplementedError

    def ad_of(self, t_ms: float) -> float:
        """AD (ms de interchegada) vigente no instante ``t_ms``."""
        if not self._segmentos:
            return self.P.ad_fixed
        t = float(t_ms)
        if t >= self.horizonte_ms:
            self.ad_of_extrapolado += 1
            return self._segmentos[-1].ad_ms
        i = bisect.bisect_right(self._inicios, t) - 1
        i = max(0, min(i, len(self._segmentos) - 1))
        return self._segmentos[i].ad_ms

    def segmentos(self) -> list[Segmento]:
        return list(self._segmentos)

    def rotulo_em(self, t_ms: float) -> str:
        if not self._segmentos:
            return "?"
        i = bisect.bisect_right(self._inicios, float(t_ms)) - 1
        i = max(0, min(i, len(self._segmentos) - 1))
        return self._segmentos[i].rotulo

    # ------------------------------------------------------- caracterização
    def limiar_critico_ms(self) -> float:
        """AD abaixo do qual o instante é considerado de demanda crítica."""
        ads = [s.ad_ms for s in self._segmentos]
        lo, hi = min(ads), max(ads)
        return lo + FRACAO_LIMIAR_CRITICO * (hi - lo)

    def janelas_criticas(self) -> list[tuple[float, float]]:
        """Intervalos contíguos com AD <= limiar crítico (demanda alta)."""
        limiar = self.limiar_critico_ms()
        janelas: list[tuple[float, float]] = []
        for s in self._segmentos:
            if s.ad_ms <= limiar:
                if janelas and abs(janelas[-1][1] - s.t0) < 1e-6:
                    janelas[-1] = (janelas[-1][0], s.t1)
                else:
                    janelas.append((s.t0, s.t1))
        return janelas

    def tempo_por_nivel(self) -> dict[str, float]:
        """Horas em cada rótulo de nível (para documentar o regime)."""
        acc: dict[str, float] = {}
        for s in self._segmentos:
            acc[s.rotulo] = acc.get(s.rotulo, 0.0) + s.duracao_ms / HORA
        return dict(sorted(acc.items(), key=lambda kv: -kv[1]))

    def n_trocas_nivel(self) -> int:
        trocas = 0
        for a, b in zip(self._segmentos, self._segmentos[1:]):
            if a.rotulo != b.rotulo:
                trocas += 1
        return trocas

    def resumo(self) -> dict:
        ads = [s.ad_ms for s in self._segmentos]
        return {
            "regime": self.nome,
            "descricao": self.descricao,
            "seed_regime": self.seed,
            "horizonte_h": round(self.horizonte_ms / HORA, 2),
            "ad_min_ms": round(min(ads), 1),
            "ad_max_ms": round(max(ads), 1),
            "ad_medio_ms": round(
                sum(s.ad_ms * s.duracao_ms for s in self._segmentos)
                / max(self.horizonte_ms, 1e-9), 1),
            "limiar_critico_ms": round(self.limiar_critico_ms(), 1),
            "horas_criticas": round(
                sum(t1 - t0 for t0, t1 in self.janelas_criticas()) / HORA, 2),
            "n_janelas_criticas": len(self.janelas_criticas()),
            "n_trocas_nivel": self.n_trocas_nivel(),
            "tempo_por_nivel_h": self.tempo_por_nivel(),
        }

    # -------------------------------------------------------------- saídas
    def para_csv(self, caminho: str | Path) -> Path:
        caminho = Path(caminho)
        caminho.parent.mkdir(parents=True, exist_ok=True)
        with caminho.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh, delimiter=";")
            w.writerow(["Regime", "T0_ms", "T1_ms", "AD_ms", "Nivel", "Critico"])
            limiar = self.limiar_critico_ms()
            for s in self._segmentos:
                w.writerow([self.nome, round(s.t0, 1), round(s.t1, 1),
                            round(s.ad_ms, 1), s.rotulo,
                            int(s.ad_ms <= limiar)])
        return caminho

    def serie(self, passo_ms: float = 5 * MINUTO) -> tuple[np.ndarray, np.ndarray]:
        """Série (t_ms, ad_ms) para gráficos."""
        n = int(math.ceil(self.horizonte_ms / passo_ms)) + 1
        ts = np.arange(n) * passo_ms
        return ts, np.array([self.ad_of(t) for t in ts])


def _nivel(ad: float) -> str:
    """Rótulo qualitativo padronizado a partir do AD (menor AD = mais demanda)."""
    if ad <= 45_000:
        return "alta"
    if ad <= 80_000:
        return "media"
    return "baixa"


class RegimeEstacionario(RegimeDemanda):
    """O ciclo do projeto: rampa de subida, rampa de descida e vale (config)."""

    nome = "estacionario"
    descricao = ("Ciclo determinístico do config.properties (upTime/highTime/"
                 "downTime/lowTime). É a premissa que o DT assume.")

    def _construir_segmentos(self):
        P = self.P
        ciclo = P.up_time + P.high_time + P.down_time + P.low_time
        if ciclo <= 0:
            self._segmentos = [Segmento(0.0, self.horizonte_ms, P.ad_fixed, "fixo")]
            return
        passo = 5 * MINUTO  # discretização fina o suficiente para as rampas
        segs: list[Segmento] = []
        t = 0.0
        while t < self.horizonte_ms:
            ad = self._ad_ciclico(t % ciclo)
            segs.append(Segmento(t, min(t + passo, self.horizonte_ms), ad, _nivel(ad)))
            t += passo
        self._segmentos = segs

    def ad_of(self, t_ms: float) -> float:
        """AD contínuo exato do projeto (sem discretização de 5 min).

        Isso garante que o regime ``estacionario`` reproduza **exatamente** a
        dinâmica do ambiente original; é a base da checagem de fidelidade em
        ``verificar.py``. Os segmentos (passo de 5 min) servem apenas para
        metadados e janelas críticas.
        """
        P = self.P
        ciclo = P.up_time + P.high_time + P.down_time + P.low_time
        if ciclo <= 0:
            return P.ad_fixed
        return self._ad_ciclico(float(t_ms) % ciclo)

    def _ad_ciclico(self, t: float) -> float:
        P = self.P
        if t < P.up_time:
            return P.ad_min + (P.ad_max - P.ad_min) * (t / P.up_time)
        if t < P.up_time + P.high_time:
            return P.ad_max
        if t < P.up_time + P.high_time + P.down_time:
            decorrido = t - (P.up_time + P.high_time)
            return P.ad_max - (P.ad_max - P.ad_min) * (decorrido / P.down_time)
        return P.ad_min


class RegimePatamares(RegimeDemanda):
    """Degraus longos: alta -> baixa -> média, repetidos, sem rampa.

    A mudança é instantânea. Um controlador que suaviza a demanda (EWMA) chega
    atrasado; um oráculo que assume ciclo com rampas não reconhece o formato.
    """

    nome = "patamares"
    descricao = ("Degraus de 3 h em demanda alta (adMin), 2 h em baixa (adMax) e "
                 "2 h em média, repetidos. Sem rampa: a premissa de ciclo suave "
                 "do DT é violada.")

    def _construir_segmentos(self):
        P = self.P
        alto = P.ad_min
        baixo = P.ad_max
        medio = 0.5 * (P.ad_min + P.ad_max)
        bloco = [
            (3 * HORA, alto, "alta"),
            (1 * HORA, baixo, "baixa"),
            (2 * HORA, medio, "media"),
            (1 * HORA, baixo, "baixa"),
        ]
        periodo = sum(d for d, _, _ in bloco)
        segs: list[Segmento] = []
        t = 0.0
        while t < self.horizonte_ms:
            for dur, ad, rot in bloco:
                if t >= self.horizonte_ms:
                    break
                segs.append(Segmento(t, min(t + dur, self.horizonte_ms), ad, rot))
                t += dur
            if periodo <= 0:  # proteção contra config degenerada
                break
        self._segmentos = segs


class RegimeMarkov(RegimeDemanda):
    """Cadeia de Markov de 3 níveis de AD, com permanência aleatória.

    Níveis: alta (adMin), média e baixa (adMax). A cada 5 min a cadeia pode
    trocar de nível; a diagonal é alta para produzir permanências de ~1 h. O
    instante de troca é aleatório e **desconhecido pelo controlador**, o que é
    o ponto do experimento: não há ciclo a memorizar.
    """

    nome = "markov"
    descricao = ("Cadeia de Markov de 3 níveis (alta/média/baixa) com troca a "
                 "cada 5 min e permanência média de ~1 h. Nenhum ciclo "
                 "periódico: o DT não tem como reconstruir a demanda.")

    # Ordem dos níveis: 0=alta (mais demanda), 1=média, 2=baixa
    P_PERMANECER = 0.85

    def __init__(self, params=None, seed: int = 0, horizonte_ms=None,
                 p_permanecer: float | None = None):
        if p_permanecer is not None:
            self.P_PERMANECER = float(p_permanecer)
        super().__init__(params=params, seed=seed, horizonte_ms=horizonte_ms)

    def _construir_segmentos(self):
        P = self.P
        niveis = [P.ad_min, 0.5 * (P.ad_min + P.ad_max), P.ad_max]
        rotulos = ["alta", "media", "baixa"]
        passo = 5 * MINUTO
        # Matriz de transição: com prob. p permanece; senão divide entre os
        # outros dois níveis.
        p = float(np.clip(self.P_PERMANECER, 0.0, 0.999))
        mat = np.full((3, 3), (1.0 - p) / 2.0)
        np.fill_diagonal(mat, p)

        estado = int(self.rng.integers(0, 3))
        segs: list[Segmento] = []
        t = 0.0
        while t < self.horizonte_ms:
            # permanência: número de blocos de 5 min até a próxima troca
            blocos = max(2, int(self.rng.geometric(1.0 - p)))
            fim = min(t + blocos * passo, self.horizonte_ms)
            segs.append(Segmento(t, fim, float(niveis[estado]), rotulos[estado]))
            t = fim
            estado = int(self.rng.choice(3, p=mat[estado]))
        self._segmentos = [s for s in segs if s.t1 > s.t0]


class RegimeChoque(RegimeDemanda):
    """Ciclo do projeto + surto de demanda em horário fixo.

    Entre 8 h e 10 h o AD cai para ``adMin`` (demanda máxima) e volta ao ciclo.
    Adiciona um segundo surto curto (14 h–15 h) para testar recuperação. É o
    cenário típico de "evento": o DT continua aplicando a fórmula do ciclo e
    subestima a demanda no surto.
    """

    nome = "choque"
    descricao = ("Ciclo do projeto com dois surtos de demanda: 8–10 h e 14–15 h "
                 "em adMin. O DT não modela surtos; a premissa estacionária é "
                 "violada de forma abrupta.")

    SURTOS = ((8 * HORA, 10 * HORA), (14 * HORA, 15 * HORA))

    def _construir_segmentos(self):
        P = self.P
        ciclo = P.up_time + P.high_time + P.down_time + P.low_time
        if ciclo <= 0:
            ciclo = self.horizonte_ms
        passo = 5 * MINUTO
        segs: list[Segmento] = []
        t = 0.0
        while t < self.horizonte_ms:
            fim = min(t + passo, self.horizonte_ms)
            em_surto = any(a <= t < b for a, b in self.SURTOS)
            if em_surto:
                ad, rot = P.ad_min, "surto"
            else:
                ad = self._ad_ciclico(t % ciclo)
                rot = _nivel(ad)
            if segs and segs[-1].rotulo == rot and abs(segs[-1].ad_ms - ad) < 1e-6:
                ult = segs[-1]
                segs[-1] = Segmento(ult.t0, fim, ad, rot)
            else:
                segs.append(Segmento(t, fim, ad, rot))
            t = fim
        self._segmentos = segs

    def _ad_ciclico(self, t: float) -> float:
        P = self.P
        if t < P.up_time:
            return P.ad_min + (P.ad_max - P.ad_min) * (t / P.up_time)
        if t < P.up_time + P.high_time:
            return P.ad_max
        if t < P.up_time + P.high_time + P.down_time:
            decorrido = t - (P.up_time + P.high_time)
            return P.ad_max - (P.ad_max - P.ad_min) * (decorrido / P.down_time)
        return P.ad_min


def criar_regime(nome: str, params: RLParams | None = None, seed: int = 0,
                 horizonte_ms: float | None = None) -> RegimeDemanda:
    """Fábrica de regimes por nome (usada pela CLI e pelos scripts)."""
    P = params or load_params()
    nome = str(nome).strip().lower()
    if nome not in NOMES_REGIMES:
        raise ValueError(f"regime desconhecido: {nome!r} "
                         f"(opções: {', '.join(NOMES_REGIMES)})")
    cls = {
        "estacionario": RegimeEstacionario,
        "patamares": RegimePatamares,
        "markov": RegimeMarkov,
        "choque": RegimeChoque,
    }[nome]
    return cls(params=P, seed=seed, horizonte_ms=horizonte_ms)


def criar_regimes(nomes, params=None, seed: int = 0,
                  horizonte_ms: float | None = None) -> list[RegimeDemanda]:
    return [criar_regime(n, params=params, seed=seed, horizonte_ms=horizonte_ms)
            for n in nomes]


if __name__ == "__main__":  # pragma: no cover - utilitário de inspeção
    import argparse

    ap = argparse.ArgumentParser(description="Inspeciona/exporta regimes de demanda")
    ap.add_argument("--regimes", nargs="+", default=list(NOMES_REGIMES))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).parent / "resultados")
    args = ap.parse_args()
    for nome in args.regimes:
        r = criar_regime(nome, seed=args.seed)
        print(r.resumo())
        r.para_csv(args.out_dir / f"regime_{nome}.csv")
