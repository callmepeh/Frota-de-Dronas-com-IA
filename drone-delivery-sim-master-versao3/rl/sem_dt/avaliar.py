# -*- coding: utf-8 -*-
"""
Avaliação comparativa do experimento "sem DT".

Protocolo
---------
- **Regimes de teste** (padrão): todos os quatro — ``estacionario``,
  ``patamares``, ``markov`` e ``choque``. As políticas aprendidas são treinadas
  apenas em ``estacionario`` + ``patamares``; ``markov`` e ``choque`` são
  regimes **nunca vistos**, e é aí que a diferença entre "aprender a operar" e
  "consultar um oráculo estacionário" deveria aparecer.
- **Seeds de teste** comuns (padrão 1..10) para todas as políticas: mesma
  sequência de chegadas e de missões, comparação pareada.
- **Sintonia da reativa** com seeds e regimes de *treino* (padrão
  ``estacionario``/``patamares``, seeds 9001-9003). A reativa entra no teste
  sem ter visto os cenários — o mesmo handicap do agente.
- **Oráculo de frota fixa** por regime, calculado por simulação exaustiva nas
  próprias seeds de teste. É um limite superior *hindsight* (escolhe a melhor
  frota depois de ver tudo), por isso é chamado de oráculo e não de baseline.

Saídas (em ``--out-dir``, padrão ``sem_dt/resultados``)
------------------------------------------------------
- ``politicas_<execucao>.csv`` — uma linha por (política, regime, seed).
- ``resumo_por_regime.csv`` — médias e IC 95%.
- ``resumo_geral.csv`` — médias por política (todos os regimes).
- ``comparacao_vs_<ref>.csv`` — diferenças pareadas por regime, com IC.
- ``regret_vs_oraculo.csv`` — distância de cada política ao oráculo de frota
  fixa do regime.
- ``sintonia_reativa.csv``, ``oraculo_frota_fixa.csv``,
  ``oraculo_escolhido.csv``, ``regimes.csv``.
- ``RELATORIO.md`` — tabelas prontas + leitura automática dos números.
- ``figuras/regimes_demanda.png`` e ``figuras/comparacao_regimes.png``.

Exemplo (a partir de ``rl/``)::

    python3 sem_dt/avaliar.py --regimes estacionario patramares markov choque \
        --seeds 1 2 3 4 5 \
        --politicas estatico:60 reativa dt dt_informado \
                     agente:sem_dt/modelos/dqn_sem_dt_v4_seed42.zip:v4 \
                     agente:modelos/dqn_drone_fleet_v2.zip:v2
"""
from __future__ import annotations

import argparse
import math
import sys
import textwrap
from pathlib import Path

import numpy as np

_DIR = Path(__file__).resolve().parent
_RAIZ_RL = _DIR.parent
for _p in (str(_RAIZ_RL), str(_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from baselines import (  # noqa: E402
    Estatico, PoliticaAgente, PoliticaDT, Reativa,
    oraculo_frota_fixa, sintonizar_reativa,
)
from drone_fleet_env import load_params  # noqa: E402
from motor import agregar, escrever_csv, rodar_episodio, t_critico_95  # noqa: E402
from regimes import NOMES_REGIMES, criar_regime  # noqa: E402

SERIE_PASSO_MIN = 5.0


# --------------------------------------------------------------- políticas
def construir_politicas(specs: list[str], P, cfg_reativa) -> list:
    """Monta as políticas a partir das especificações da CLI."""
    politicas = []
    for spec in specs:
        partes = spec.split(":")
        tipo = partes[0].strip().lower()
        if tipo == "estatico":
            frota = int(partes[1]) if len(partes) > 1 else 60
            politicas.append(Estatico(frota))
        elif tipo == "reativa":
            politicas.append(Reativa(cfg_reativa, nome="Reativa"))
        elif tipo in ("dt", "dt_informado"):
            alvo = float(partes[1]) if len(partes) > 1 else None
            politicas.append(PoliticaDT(informado=(tipo == "dt_informado"),
                                        target_mmt_min=alvo))
        elif tipo == "agente":
            if len(partes) < 2:
                raise SystemExit(f"especifique o modelo: agente:<caminho>:<obs>\n"
                                 f"recebido: {spec!r}")
            caminho = partes[1]
            obs = partes[2] if len(partes) > 2 else "v4"
            algo = partes[3] if len(partes) > 3 else "dqn"
            nome = f"Agente({Path(caminho).stem},{obs})"
            politicas.append(PoliticaAgente(caminho, nome=nome, algo=algo,
                                            obs_version=obs))
        else:
            raise SystemExit(f"política desconhecida: {spec!r}")
    return politicas


# --------------------------------------------------------------- métricas
METRICAS_CHAVE = ("SLA_pct", "MMT_medio_min", "MMT_P95_min", "Frota_media",
                  "Fila_media", "Aluguel_drone_h", "Critico_SLA_pct",
                  "Reforco_min_medio")


def diferencas_pareadas(linhas: list[dict], referencia: str) -> list[dict]:
    """Δ = política − referência, pareado por (regime, seed), com IC 95%."""
    indexado: dict[tuple, dict] = {}
    for r in linhas:
        indexado[(r["Regime"], r["Seed"], r["Politica"])] = r
    politicas = sorted({r["Politica"] for r in linhas})
    regimes = sorted({r["Regime"] for r in linhas})
    saida = []
    for pol in politicas:
        if pol == referencia:
            continue
        for regime in regimes + ["TODOS"]:
            deltas = {m: [] for m in METRICAS_CHAVE}
            for (reg, seed, p), r in indexado.items():
                if p != pol or (regime != "TODOS" and reg != regime):
                    continue
                ref = indexado.get((reg, seed, referencia))
                if ref is None:
                    continue
                for m in METRICAS_CHAVE:
                    a, b = r.get(m), ref.get(m)
                    if isinstance(a, (int, float)) and isinstance(b, (int, float)) \
                            and not (isinstance(a, float) and math.isnan(a)) \
                            and not (isinstance(b, float) and math.isnan(b)):
                        deltas[m].append(float(a) - float(b))
            linha = {"Politica": pol, "Referencia": referencia,
                     "Regime": regime, "n": max((len(v) for v in deltas.values()), default=0)}
            for m, v in deltas.items():
                if not v:
                    linha[f"d_{m}"] = float("nan")
                    linha[f"d_{m}_ic95"] = float("nan")
                    continue
                arr = np.array(v)
                linha[f"d_{m}"] = round(float(arr.mean()), 3)
                linha[f"d_{m}_ic95"] = (round(float(t_critico_95(arr.size)
                                                    * arr.std(ddof=1) / math.sqrt(arr.size)), 3)
                                        if arr.size > 1 else float("nan"))
            saida.append(linha)
    return saida


def regret(politicas_resumo: list[dict], oraculo: list[dict]) -> list[dict]:
    """Distância ao oráculo de frota fixa do regime (valores > 0 = pior)."""
    orac = {o["Regime"]: o for o in oraculo}
    saida = []
    for r in politicas_resumo:
        o = orac.get(r["Regime"])
        if o is None:
            continue
        saida.append({
            "Politica": r["Politica"],
            "Regime": r["Regime"],
            "SLA_pol": r["SLA_pct_media"],
            "SLA_oraculo": round(o["SLA_pct"], 2),
            "d_SLA_pp": round(o["SLA_pct"] - r["SLA_pct_media"], 2),
            "Frota_pol": r["Frota_media_media"],
            "Frota_oraculo": o["Frota_fixa"],
            "d_Frota": round(r["Frota_media_media"] - o["Frota_fixa"], 2),
            "MMT_pol": r["MMT_medio_min_media"],
            "MMT_oraculo": round(o["MMT_medio_min"], 2),
            "d_MMT": round(r["MMT_medio_min_media"] - o["MMT_medio_min"], 2),
        })
    return saida


# ---------------------------------------------------------------- figuras
def figura_regimes(regimes, caminho: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10})
    fig, axes = plt.subplots(len(regimes), 1, figsize=(10, 2.6 * len(regimes)),
                             sharex=True, squeeze=False)
    for ax, reg in zip(axes[:, 0], regimes):
        t, ad = reg.serie(passo_ms=SERIE_PASSO_MIN * 60_000)
        ax.plot(t / 3_600_000, np.array(ad) / 60_000, lw=1.2, color="tab:blue")
        for t0, t1 in reg.janelas_criticas():
            ax.axvspan(t0 / 3_600_000, t1 / 3_600_000, color="tab:red", alpha=0.12)
        ax.set_ylabel("AD médio\n(min)")
        ax.set_title(f"{reg.nome} — " + textwrap.fill(reg.descricao, 95,
                                                     subsequent_indent="    "),
                     fontsize=8.5, loc="left")
        ax.axvline(0, lw=0.8, color="k", alpha=0.4)
        ax.grid(alpha=0.25)
        ax.tick_params(axis="y", labelsize=8)
    axes[-1, 0].set_xlabel("Tempo de simulação (h)   "
                           "(faixa vermelha = janela crítica de demanda)")
    fig.tight_layout()
    caminho.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(caminho, dpi=140)
    plt.close(fig)


def figura_comparacao(series: dict, regimes, caminho: Path):
    """Frota comprometida e fila médias (entre seeds) por regime."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9})
    politicas = sorted({p for (p, _) in series})
    cores = plt.cm.tab10(np.linspace(0, 1, max(len(politicas), 1)))
    fig, axes = plt.subplots(2, len(regimes), figsize=(4.2 * len(regimes), 6),
                             sharex=True, squeeze=False)
    for j, reg in enumerate(regimes):
        for k, pol in enumerate(politicas):
            arr = series.get((pol, reg.nome))
            if arr is None:
                continue
            t, frota, fila = arr
            cor = cores[k % len(cores)]
            axes[0, j].plot(t, frota, lw=1.3, color=cor, label=pol)
            axes[1, j].plot(t, fila, lw=1.3, color=cor)
        axes[0, j].set_title(reg.nome)
        axes[0, j].set_ylabel("Frota comprometida")
        axes[1, j].set_ylabel("Fila (pedidos)")
        axes[1, j].set_xlabel("Tempo (h)")
        axes[0, j].grid(alpha=0.25)
        axes[1, j].grid(alpha=0.25)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 5),
               fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    caminho.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(caminho, dpi=140)
    plt.close(fig)


# --------------------------------------------------------------- relatório
def _tab(linhas: list[dict], colunas: list[tuple[str, str, str]]) -> str:
    """Tabela markdown. colunas = (chave, cabeçalho, formato)."""
    cab = "| " + " | ".join(c[1] for c in colunas) + " |"
    sep = "|" + "|".join("---" for _ in colunas) + "|"
    corpo = []
    for r in linhas:
        cels = []
        for chave, _, fmt in colunas:
            v = r.get(chave, "")
            if isinstance(v, float) and (math.isnan(v)):
                cels.append("—")
            elif isinstance(v, (int, float)):
                cels.append(fmt.format(v) if fmt else str(v))
            else:
                cels.append(str(v))
        corpo.append("| " + " | ".join(cels) + " |")
    return "\n".join([cab, sep, *corpo])


def degradacao_por_regime(resumo_regime: list[dict],
                          referencia: str = "estacionario") -> list[dict]:
    """SLA e MMT de cada política em cada regime + Δ frente ao regime base.

    É a tabela que responde diretamente "o controlador aguenta quando a
    demanda deixa de ser a que ele assume?".
    """
    politicas = sorted({r["Politica"] for r in resumo_regime})
    regimes = sorted({r["Regime"] for r in resumo_regime})
    saida = []
    for pol in politicas:
        linha = {"Politica": pol}
        base = next((r for r in resumo_regime
                     if r["Politica"] == pol and r["Regime"] == referencia), None)
        for regime in regimes:
            r = next((x for x in resumo_regime
                      if x["Politica"] == pol and x["Regime"] == regime), None)
            if r is None:
                continue
            linha[f"SLA[{regime}]"] = r["SLA_pct_media"]
            linha[f"dSLA[{regime}]"] = (round(r["SLA_pct_media"] - base["SLA_pct_media"], 2)
                                        if base is not None else float("nan"))
            linha[f"dMMT[{regime}]"] = (round(r["MMT_medio_min_media"]
                                              - base["MMT_medio_min_media"], 2)
                                         if base is not None else float("nan"))
        slas = [linha[f"SLA[{r2}]"] for r2 in regimes if f"SLA[{r2}]" in linha]
        linha["amplitude_SLA"] = round(max(slas) - min(slas), 2) if slas else float("nan")
        mmts = [linha[f"dMMT[{r2}]"] for r2 in regimes if f"dMMT[{r2}]" in linha]
        linha["amplitude_MMT"] = round(max(mmts) - min(mmts), 2) if mmts else float("nan")
        saida.append(linha)
    return saida


def _leitura(resumo_regime: list[dict], deltas: list[dict], ref: str,
             regret_rows: list[dict], regimes_vistos: set[str],
             meta_sla: float = 0.90,
             degradacao: list[dict] | None = None) -> list[str]:
    """Frases geradas a partir dos números (nada é afirmado sem dado)."""
    frases: list[str] = []
    if degradacao:
        ordenado = sorted(degradacao, key=lambda r: r.get("amplitude_SLA", 0))
        mais, menos = ordenado[0], ordenado[-1]
        frases.append(
            f"- **Robustez à mudança de regime**: menor amplitude de SLA = "
            f"{mais['Politica']} ({mais['amplitude_SLA']:.2f} p.p.); maior = "
            f"{menos['Politica']} ({menos['amplitude_SLA']:.2f} p.p.).")
        frases.append(
            "- Um controlador com a mesma estrutura de controle mas com o modelo "
            "de demanda errado aparece com amplitude alta; com o modelo certo, "
            "amplitude baixa. Se os dois aparecem juntos na tabela (ex.: `DT@50min` "
            "e `DT_informado@50min`), a diferença entre eles é o valor do modelo.")
    for regime in sorted({r["Regime"] for r in resumo_regime}):
        do_regime = [r for r in resumo_regime if r["Regime"] == regime]
        viaveis = [r for r in do_regime if r["SLA_pct_media"] >= 100 * meta_sla]
        melhor_sla = max(do_regime, key=lambda r: r["SLA_pct_media"])
        generalizacao = "não visto no treino" if regime not in regimes_vistos else "visto no treino"
        texto = (f"- **{regime}** ({generalizacao}): melhor SLA = "
                 f"{melhor_sla['Politica']} ({melhor_sla['SLA_pct_media']:.1f}%).")
        if viaveis:
            menor_frota = min(viaveis, key=lambda r: r["Frota_media_media"])
            texto += (f" Entre as que atingem SLA ≥ {100*meta_sla:.0f}%, a menor frota "
                      f"média é {menor_frota['Politica']} "
                      f"({menor_frota['Frota_media_media']:.1f} drones, "
                      f"SLA {menor_frota['SLA_pct_media']:.1f}%).")
        frases.append(texto)
    for d in sorted(deltas, key=lambda r: (r["Regime"], r["Politica"])):
        if d["Regime"] != "TODOS":
            continue
        frases.append(
            f"- **{d['Politica']} vs {ref}** (todos os regimes): ΔSLA = "
            f"{d['d_SLA_pct']:+.2f} p.p. [IC {d['d_SLA_pct_ic95']:+.2f}], "
            f"ΔMMT = {d['d_MMT_medio_min']:+.2f} min [IC {d['d_MMT_medio_min_ic95']:+.2f}], "
            f"Δfrota = {d['d_Frota_media']:+.2f} [IC {d['d_Frota_media_ic95']:+.2f}].")
    for r in regret_rows:
        # Só compara frota quando o serviço é comparável; caso contrário a
        # leitura seria enganosa (usar menos drones com SLA muito pior).
        if abs(r["d_SLA_pp"]) <= 2.0:
            frases.append(
                f"- **{r['Politica']} / {r['Regime']}**: serviço a "
                f"{r['d_SLA_pp']:+.1f} p.p. de SLA e {r['d_MMT']:+.1f} min de MMT do "
                f"oráculo de frota fixa ({r['Frota_oraculo']} drones), usando "
                f"{abs(r['d_Frota']):.1f} drones {'a menos' if r['d_Frota'] < 0 else 'a mais'}.")
        else:
            frases.append(
                f"- **{r['Politica']} / {r['Regime']}**: perde "
                f"{r['d_SLA_pp']:+.1f} p.p. de SLA e {r['d_MMT']:+.1f} min de MMT frente "
                f"ao oráculo de frota fixa ({r['Frota_oraculo']} drones).")
    return frases


def gerar_relatorio(args, regimes, resumo_regime, resumo_geral, deltas, ref,
                    regret_rows, oraculo_escolhido, cfg_reativa,
                    degradacao: list[dict] | None = None) -> str:
    """RELATORIO.md com tabelas e leitura automática."""
    regimes_vistos = set(getattr(args, "regimes_treino", []) or [])
    colunas_reg = [("Politica", "Política", "{}"), ("Regime", "Regime", "{}"),
                   ("SLA_pct_media", "SLA %", "{:.1f}"),
                   ("Critico_SLA_pct_media", "SLA crítico %", "{:.1f}"),
                   ("MMT_medio_min_media", "MMT (min)", "{:.2f}"),
                   ("MMT_P95_min_media", "P95 (min)", "{:.2f}"),
                   ("Frota_media_media", "Frota média", "{:.1f}"),
                   ("Fila_media_media", "Fila média", "{:.2f}"),
                   ("Aluguel_drone_h_media", "Aluguel (drone·h)", "{:.1f}"),
                   ("CPU_decisao_ms_media", "CPU/decisão (ms)", "{:.4f}")]
    colunas_delta = [("Regime", "Regime", "{}"), ("Politica", "Política", "{}"),
                     ("d_SLA_pct", "ΔSLA (p.p.)", "{:+.2f}"),
                     ("d_SLA_pct_ic95", "IC95", "{:.2f}"),
                     ("d_MMT_medio_min", "ΔMMT (min)", "{:+.2f}"),
                     ("d_MMT_medio_min_ic95", "IC95", "{:.2f}"),
                     ("d_Frota_media", "Δfrota", "{:+.2f}"),
                     ("d_Frota_media_ic95", "IC95", "{:.2f}"),
                     ("d_Critico_SLA_pct", "ΔSLA crítico", "{:+.2f}")]
    colunas_regret = [("Politica", "Política", "{}"), ("Regime", "Regime", "{}"),
                      ("Frota_oraculo", "Frota oráculo", "{:.0f}"),
                      ("d_Frota", "Δfrota", "{:+.1f}"),
                      ("d_SLA_pp", "ΔSLA vs oráculo (p.p.)", "{:+.1f}"),
                      ("d_MMT", "ΔMMT vs oráculo (min)", "{:+.1f}")]
    colunas_oraculo = [("Regime", "Regime", "{}"), ("Frota_fixa", "Frota", "{:.0f}"),
                       ("SLA_pct", "SLA %", "{:.1f}"),
                       ("MMT_medio_min", "MMT (min)", "{:.2f}"),
                       ("Criterio", "Critério", "{}")]

    linhas = [
        "# Relatório — experimento sem Digital Twin", "",
        "Gerado por `rl/sem_dt/avaliar.py`. Todos os números vêm de simulação "
        "a eventos discretos com as mesmas seeds para todas as políticas.", "",
        "## Protocolo desta execução", "",
        f"- regimes de teste: `{', '.join(r.nome for r in regimes)}`;",
        f"- seeds de teste: `{args.seeds}`;",
        f"- regimes de treino do agente: `{', '.join(args.regimes_treino)}`;",
        f"- referência das diferenças pareadas: `{ref}`;",
        f"- reativa sintonizada em `{', '.join(args.sintonizar_regimes)}` "
        f"com as seeds `{args.sintonizar_seeds}` — nunca nas seeds de teste;",
        f"- configuração reativa escolhida: `{cfg_reativa.rotulo()}`;",
        "- oráculo de frota fixa: melhor frota **fixa** por regime, escolhida "
        "por simulação exaustiva nas próprias seeds de teste (limite superior "
        "hindsight).", "",
        "## 1. Resumo por regime", "",
        _tab(resumo_regime, colunas_reg), "",
        "## 2. Resumo geral (todos os regimes)", "",
        _tab(resumo_geral, [("Politica", "Política", "{}"),
                            ("SLA_pct_media", "SLA %", "{:.1f}"),
                            ("MMT_medio_min_media", "MMT (min)", "{:.2f}"),
                            ("MMT_P95_min_media", "P95 (min)", "{:.2f}"),
                            ("Frota_media_media", "Frota média", "{:.1f}"),
                            ("Fila_media_media", "Fila média", "{:.2f}"),
                            ("Aluguel_drone_h_media", "Aluguel (drone·h)", "{:.1f}")]), "",
        "## 3. Degradação ao mudar de regime", "",
        _tab(sorted(degradacao or [], key=lambda r: r.get("amplitude_SLA", 0)), [
            ("Politica", "Política", "{}"),
            *[(f"SLA[{r.nome}]", f"SLA {r.nome}", "{:.1f}") for r in regimes],
            *[(f"dSLA[{r.nome}]", f"ΔSLA {r.nome}", "{:+.1f}") for r in regimes],
            ("amplitude_SLA", "Amplitude (p.p.)", "{:.2f}"),
        ]), "",
        "A coluna **amplitude** é `máx − mín` do SLA entre os regimes: é a "
        "medida direta de robustez à mudança de regime, independente de "
        "qual regime é o melhor.", "",
        "ΔSLA é a diferença em pontos percentuais frente ao regime "
        "`estacionario` (o único que o DT assume). Leitura: um controlador que "
        "depende de um modelo de demanda específico perde serviço quando o "
        "regime muda; um controlador sem modelo não tem o que perder.", "",
        "## 4. Diferenças pareadas frente a `" + ref + "`", "",
        _tab([d for d in deltas], colunas_delta), "",
        "Δ > 0 em SLA significa melhor serviço; Δ > 0 em MMT/frota/fila "
        "significa pior. O IC é a 95% sobre as diferenças por (regime, seed).", "",
        "## 5. Oráculo de frota fixa (limite hindsight)", "",
        _tab(oraculo_escolhido, colunas_oraculo), "",
        "## 6. Regret frente ao oráculo", "",
        _tab(regret_rows, colunas_regret), "",
        "Δ positivo = pior que o oráculo. Δfrota negativo significa usar menos "
        "drones que a frota fixa necessária para 90% de SLA — o que só é uma "
        "vantagem quando o ΔSLA correspondente está perto de zero.", "",
        "## 7. Leitura automática", "",
        *_leitura(resumo_regime, deltas, ref, regret_rows, regimes_vistos,
                  meta_sla=args.meta_sla, degradacao=degradacao), "",
        "## 8. Como reproduzir", "",
        "```bash",
        "cd rl",
        "python3 sem_dt/treinar.py --obs-version v4 --timesteps 200000 --seeds 42 43",
        "python3 sem_dt/avaliar.py \\",
        "  --regimes " + " ".join(r.nome for r in regimes) + " \\",
        "  --seeds " + " ".join(str(s) for s in args.seeds) + " \\",
        "  --politicas " + " ".join(args.politicas),
        "```", "",
        "> Limitações: a emulação é validada contra os CSVs do simulador Java, "
        "mas as conclusões valem primeiro para este ambiente; os regimes "
        "`markov`/`choque` são sintéticos e documentados em `regimes.py`; o "
        "oráculo hindsight é otimista por construção.",
    ]
    return "\n".join(linhas) + "\n"


# ------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Avaliação sem DT sob regimes de demanda")
    ap.add_argument("--regimes", nargs="+", default=list(NOMES_REGIMES),
                    choices=list(NOMES_REGIMES))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(1, 11)))
    ap.add_argument("--politicas", nargs="+",
                    default=["estatico:60", "reativa", "dt", "dt_informado"])
    ap.add_argument("--referencia", default="dt",
                    help="política de referência para as diferenças pareadas")
    ap.add_argument("--regimes-treino", nargs="+", default=["estacionario", "patamares"],
                    help="regimes vistos no treino (usado no relatório)")
    ap.add_argument("--sintonizar-regimes", nargs="+", default=["estacionario", "patamares"])
    ap.add_argument("--sintonizar-seeds", nargs="+", type=int, default=[9001, 9002, 9003])
    ap.add_argument("--meta-sla", type=float, default=0.90)
    ap.add_argument("--meta-mmt", type=float, default=45.0)
    ap.add_argument("--grade-oraculo", type=int, nargs="+",
                    default=list(range(30, 105, 5)))
    ap.add_argument("--sem-oraculo", action="store_true")
    ap.add_argument("--obs-version-agente", default="v4",
                    help="versão de obs usada quando a política não especifica")
    ap.add_argument("--out-dir", type=Path, default=_DIR / "resultados")
    ap.add_argument("--execucao", default="padrao", help="nome da execução (prefixo dos CSVs)")
    ap.add_argument("--figuras", action="store_true", default=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    P = load_params()
    regimes = [criar_regime(n, params=P, seed=0) for n in args.regimes]
    regimes_sintonia = [criar_regime(n, params=P, seed=0) for n in args.sintonizar_regimes]

    print("[1/5] sintonia da política reativa (somente seeds/regimes de treino)")
    sintonia, cfg_reativa = sintonizar_reativa(
        P, regimes_sintonia, args.sintonizar_seeds,
        meta_sla=args.meta_sla, meta_mmt=args.meta_mmt)
    escrever_csv(sintonia, args.out_dir / "sintonia_reativa.csv")

    print("[2/5] construindo políticas")
    politicas = construir_politicas(args.politicas, P, cfg_reativa)
    ref = args.referencia
    nomes = [p.nome for p in politicas]
    if ref not in nomes:
        por_minusculas = {n.lower(): n for n in nomes}
        ref = por_minusculas.get(ref.lower(), nomes[0])
        if ref.lower() != args.referencia.lower():
            print(f"  aviso: referência {args.referencia!r} não encontrada; "
                  f"usando {ref!r}")

    print("[3/5] avaliando políticas nos regimes de teste")
    linhas: list[dict] = []
    series: dict[tuple[str, str], list] = {}
    for pol in politicas:
        for regime in regimes:
            acumula = {"t": [], "frota": [], "fila": []}
            for seed in args.seeds:
                res = rodar_episodio(pol, P, regime, seed,
                                     obs_version=getattr(pol, "obs_version",
                                                         args.obs_version_agente),
                                     coletar_serie=bool(args.figuras))
                linhas.append(res.resumo)
                if res.serie:
                    acumula["t"].append([r["Time(ms)"] for r in res.serie])
                    acumula["frota"].append([r["Comprometida"] for r in res.serie])
                    acumula["fila"].append([r["Fila"] for r in res.serie])
            if acumula["t"]:
                n = min(len(v) for v in acumula["t"])
                t = np.array(acumula["t"][0][:n]) / 3_600_000
                frota = np.mean([np.array(v[:n]) for v in acumula["frota"]], axis=0)
                fila = np.mean([np.array(v[:n]) for v in acumula["fila"]], axis=0)
                series[(pol.nome, regime.nome)] = (t, frota, fila)

    escrever_csv(linhas, args.out_dir / f"politicas_{args.execucao}.csv")
    resumo_regime = agregar(linhas, por=("Politica", "Regime"))
    resumo_geral = agregar(linhas, por=("Politica",))
    escrever_csv(resumo_regime, args.out_dir / "resumo_por_regime.csv")
    escrever_csv(resumo_geral, args.out_dir / "resumo_geral.csv")

    print("[4/5] diferenças pareadas e oráculo")
    deltas = diferencas_pareadas(linhas, ref)
    escrever_csv(deltas, args.out_dir / f"comparacao_vs_{ref}.csv")

    oraculo_todas, oraculo_escolhido = [], []
    if not args.sem_oraculo:
        oraculo_todas, oraculo_escolhido = oraculo_frota_fixa(
            P, regimes, args.seeds, grade=args.grade_oraculo,
            meta_sla=args.meta_sla)
        escrever_csv(oraculo_todas, args.out_dir / "oraculo_frota_fixa.csv")
        escrever_csv(oraculo_escolhido, args.out_dir / "oraculo_escolhido.csv")
    regret_rows = regret(resumo_regime, oraculo_escolhido) if oraculo_escolhido else []
    if regret_rows:
        escrever_csv(regret_rows, args.out_dir / "regret_vs_oraculo.csv")

    metadados_regimes = [r.resumo() for r in regimes]
    escrever_csv(metadados_regimes, args.out_dir / "regimes.csv")

    print("[5/5] relatório e figuras")
    degradacao = degradacao_por_regime(resumo_regime, referencia="estacionario")
    escrever_csv(degradacao, args.out_dir / "degradacao_por_regime.csv")
    relatorio = gerar_relatorio(args, regimes, resumo_regime, resumo_geral, deltas,
                                ref, regret_rows, oraculo_escolhido, cfg_reativa,
                                degradacao)
    (args.out_dir / "RELATORIO.md").write_text(relatorio, encoding="utf-8")
    if args.figuras:
        figura_regimes(regimes, args.out_dir / "figuras" / "regimes_demanda.png")
        figura_comparacao(series, regimes,
                          args.out_dir / "figuras" / "comparacao_regimes.png")

    print(f"\nOK — resultados em {args.out_dir}")
    print(f"  relatório: {args.out_dir / 'RELATORIO.md'}")


if __name__ == "__main__":
    main()
