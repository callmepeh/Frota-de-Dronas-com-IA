# Experimento "sem DT": dimensionamento de frota sem Digital Twin

Esta pasta implementa a linha de pesquisa proposta como **próximo passo** do
projeto: parar de perguntar "a IA bate o gêmeo digital?" e passar a perguntar
**"quando é que o gêmeo digital ainda serve?"**.

## Mapa rápido

- `ambiente.py` / `regimes.py`: ambiente v4 sem DT e geradores de demanda.
- `treinar.py`: treino DQN ou QR-DQN; recompensa `legacy`, `servico`,
  `equilibrado`, `custo` ou JSON personalizado.
- `avaliar.py`: comparação de políticas em seeds/regimes comuns.
- `verificar.py`: checagens rápidas de reprodutibilidade e fidelidade.
- `modelos/`: checkpoints históricos; novos modelos ficam em
  `modelos/rodadas/<perfil>/<algoritmo>/`.
- `resultados/`: avaliação histórica; novas rodadas devem salvar em
  `resultados/<nome-da-rodada>/`.

Os modelos históricos v4 são `modelos/dqn_sem_dt_v4_seed42.zip` e
`modelos/dqn_sem_dt_v4_seed43.zip`. A avaliação correspondente está em
`resultados/RELATORIO.md` e `resultados/resumo_geral.csv`.

### Criar a nova rodada DQN + QR-DQN

Execute a partir da pasta `rl/`. Cada algoritmo treina cinco inicializações
independentes, sem demonstrações do DT:

```bash
python3 sem_dt/treinar.py --algo dqn --obs-version v4 \
  --reward-profile servico --timesteps 200000 \
  --seeds 42 43 44 45 46 \
  --regimes-treino estacionario patamares \
  --regimes-validacao estacionario patamares markov choque \
  --eval-episodes 4 \
  --out-dir sem_dt/modelos/rodadas/servico/dqn

python3 sem_dt/treinar.py --algo qrdqn --obs-version v4 \
  --reward-profile servico --timesteps 200000 \
  --seeds 42 43 44 45 46 \
  --regimes-treino estacionario patamares \
  --regimes-validacao estacionario patamares markov choque \
  --eval-episodes 4 \
  --out-dir sem_dt/modelos/rodadas/servico/qrdqn
```

Cada modelo mantém o checkpoint escolhido pela validação, o checkpoint final,
logs e um `config_*.json` com seed, regimes, algoritmo e pesos da recompensa.
Os diretórios são separados por algoritmo para impedir colisões.

### Avaliar a rodada

Quando o treino terminar, passe os modelos treinados para o avaliador. O
exemplo abaixo compara uma seed de cada algoritmo; para resumir a variação
entre inicializações, inclua também os arquivos `seed43` a `seed46` na lista
`--politicas`. Os testes são seeds 1–10, distintas das seeds de treinamento e
validação:

```bash
python3 sem_dt/avaliar.py \
  --regimes estacionario patamares markov choque \
  --seeds 1 2 3 4 5 6 7 8 9 10 \
  --politicas dt \
    "agente:sem_dt/modelos/rodadas/servico/dqn/dqn_sem_dt_v4_seed42_reward-servico-902e1dd3.zip:v4:dqn" \
    "agente:sem_dt/modelos/rodadas/servico/qrdqn/qrdqn_sem_dt_v4_seed42_reward-servico-902e1dd3.zip:v4:qrdqn" \
  --referencia dt --execucao rodada_servico \
  --out-dir sem_dt/resultados/rodada_servico
```

Os resultados novos ficam isolados em `resultados/rodada_servico/`; os
artefatos históricos em `resultados/` não são substituídos.

O resultado do projeto até aqui é um empate estatístico: nenhuma política
aprendida supera a busca binária do DT, e todas as diferenças são trocas
(menos frota, mais fila). Continuar comparando algoritmos nesse mesmo cenário
produz mais do mesmo. Este pacote muda o desenho do experimento em três pontos,
sem alterar a mecânica do simulador:

1. **Remove o DT da observação** — o agente decide com 28 dimensões (v4), sem a
   recomendação do oráculo que a v3 usava.
2. **Remove o DT da linha de base** — compara contra controladores que também
   não usam o DT, e mede o que se perde ou se ganha com isso.
3. **Coloca o experimento no regime em que o DT não vale** — demanda não
   estacionária, com troca de regime e surtos. O DT resolve uma SPN em regime
   estacionário e reconstrói a demanda por uma fórmula cíclica fixa; medir o
   controlador sob regimes que ele não pode prever é o que separa "método" de
   "premissa".

---

## 1. O achado que orienta o desenho

Durante a implementação, a checagem `verificar.py` expôs um fato do baseline
que o projeto trata como detalhe: **com a meta de MMT do `config.properties`
(40 min), a etapa SPN + busca binária do DT nunca encontra frota viável.**

O tempo médio de serviço é a soma dos seis estágios da missão
(`2 520 000 ms` = 42 min). Como `stationary_mmt(n) = espera + 42 min`, o valor
mínimo possível é 42 min, sempre acima da meta de 40 min. Logo a busca binária
percorre `[30, 100]` e devolve `fleet_max = 100` **qualquer que seja o AD
estimado**, e a única coisa que modula a decisão é a regra de devolução de
ociosos quando a fila zera:

```
se fila == 0 e ociosos > reserva: alvo = operacional − (ociosos − reserva)
senão:                            alvo = fleet_max
```

Consequência prática: o `DT` do projeto é, na prática, um controlador
**bang-bang acionado pela fila**, não um oráculo de fila. Isso explica por que
ele é tão robusto quanto as políticas aprendidas — e por que a SPN não
demonstrou valor preditivo nos resultados anteriores. Para tornar a etapa SPN
*ativa* (e separar "modelo de demanda" de "regra de controle"), o avaliador
aceita a variante `dt:<meta>` (por exemplo, `dt:50`, meta de 50 min).

Esse diagnóstico é registrado como `INFO` em `resultados/verificacao.csv`; ele
não é um erro de implementação, é uma propriedade do baseline que o artigo
precisa declarar.

## 2. Os regimes de demanda

Quatro geradores em `regimes.py` (AD = tempo médio de interchegada em ms;
**AD menor = mais demanda**):

| Regime | O que é | O que viola no DT |
|---|---|---|
| `estacionario` | O ciclo do `config.properties` (rampas de 2,5 h + vale de 2,5 h) | nada — é exatamente a premissa do DT |
| `patamares` | Degraus de 3 h em demanda alta, 2 h baixa, 2 h média, sem rampa | a suavidade do ciclo conhecido |
| `markov` | Cadeia de Markov de 3 níveis (alta/média/baixa), troca a cada 5 min, permanência ~30 min | a existência de um ciclo previsível |
| `choque` | O ciclo do projeto + surtos de 2 h e 1 h em demanda máxima | a estacionariedade e qualquer previsibilidade |

Cada regime é **pré-computado** como uma agenda de segmentos constantes:

- `ad_of(t)` é determinístico e independente da ordem das chamadas;
- a agenda é exportável em CSV (`regime_<nome>.csv`) e desenhável;
- o mesmo objeto fornece as **janelas críticas** (AD abaixo do limiar
  `min + 25% da faixa`), usadas nas métricas de pico.

O regime `estacionario` sobrescreve `ad_of` com a fórmula contínua original,
para que a dinâmica seja **idêntica** ao `DroneFleetEnv` do projeto — é a
checagem de fidelidade em `verificar.py` (mesmas 1.342 entregas e 1.407
chegadas com a seed 1).

O RNG do regime usa `seed + 7 000 003`, separado dos streams de chegadas e de
operações: trocar de regime não altera a sequência de missões/recargas de uma
mesma seed.

## 3. Observação v4 (sem DT)

| Versão | Dims | Conteúdo |
|---|---|---|
| `v2` | 11 | estado original do projeto (fila, demanda relativa, frota, MMT EWMA, fase…) |
| `v3` | 30 | v2 + alugados ociosos, previsões, idade da fila, P95… **e a recomendação do DT + gap** |
| `v4` | **28** | v3 **sem** as duas dimensões do DT |

Em `v4` o ambiente também **não instancia** `BinarySearchDT`: a checagem
confirma `env._dt is None` depois de um episódio completo. Isso importa duas
vezes — não há vazamento de informação do oráculo para o agente, e não existe
custo escondido de busca binária no ambiente. Na `v3` o ambiente executa a
busca a cada observação; essa é a versão que a ablação compara, e é por isso
que ela não serve como medida de latência "sem DT".

## 4. Baselines sem DT

| Política | O que é | Usa DT? |
|---|---|---|
| `estatico:N` | frota fixa (padrão 60) | não |
| `reativa` | controlador proporcional em fila e MMT, com histerese e opção de devolver ociosos; sintonizado só nas seeds/regimes de treino | não |
| `dt` | busca binária do projeto como está | sim (inerte, ver §1) |
| `dt:<meta>` | mesma busca, com meta de MMT viável (ex.: `dt:50`) | sim (SPN ativa) |
| `dt_informado:<meta>` | busca binária recebendo o **AD verdadeiro** do regime | sim (modelo correto) |
| `agente:<modelo>:<obs>` | agente SB3, normalmente em `v4` | não (v4) |

A dupla `dt:50` × `dt_informado:50` é a análise mais informativa do pacote:
mesma estrutura de controle, **mesmo código**, e a única diferença é se o
controlador sabe a demanda real. Se as curvas divergirem, o valor do DT estava
no modelo de demanda, não na política.

O **oráculo de frota fixa** (`oraculo_frota_fixa`) não é baseline: é um limite
superior *hindsight*, que escolhe por simulação exaustiva a menor frota fixa
capaz de atingir 90% de SLA em cada regime. Serve para o *regret*.

## 5. Protocolo

- **Treino** do agente: regimes `estacionario` + `patamares`
  (`--regimes-treino`), seeds 42/43, 200 mil passos, hiperparâmetros idênticos
  aos de `rl/train_rl.py`.
- **Teste**: os quatro regimes, seeds 1..10, comuns a todas as políticas.
- `markov` e `choque` **nunca são vistos no treino** — é a medida de
  generalização que um oráculo estacionário não tem como oferecer.
- **Sintonia da reativa**: regimes `estacionario`/`patamares`, seeds
  9001–9003 (separadas), com meta declarada `SLA ≥ 90%` e `MMT ≤ 45 min`;
  escolhe-se a menor frota entre as configurações viáveis. A grade completa
  fica em `resultados/sintonia_reativa.csv` para auditoria.
- Todas as políticas rodam nos mesmos cenários (mesma seed = mesma sequência
  de chegadas e missões), então as diferenças são pareadas.

## 6. Arquivos

| Arquivo | Papel |
|---|---|
| `regimes.py` | geradores de demanda, agenda de segmentos, janelas críticas |
| `ambiente.py` | `AmbienteRegime`: aplica o regime desde `t=0` e implementa a obs v4 |
| `motor.py` | execução de episódios, métricas gerais e de janela crítica, agregação com IC |
| `baselines.py` | estático, reativa, DT/DT informado, agente, oráculo, sintonia |
| `treinar.py` | treino DQN/QR-DQN por versão de obs e conjunto de regimes |
| `avaliar.py` | avaliação comparativa, diferenças pareadas, regret, relatório e figuras |
| `verificar.py` | 25 checagens de corretude (dimensões, ausência de DT, fidelidade, reprodutibilidade, demanda realizada) |
| `modelos/` | checkpoints treinados e `config_*.json` com metadados de cada treino |
| `resultados/` | CSVs, `RELATORIO.md` e `figuras/` |

## 7. Como rodar

Tudo a partir de `rl/` (os scripts ajustam o `sys.path` sozinhos):

```bash
# 1) checagens rápidas (≈2 s) — devem sair todas PASS
python3 sem_dt/verificar.py

# 2) treino: v4 (sem DT), v3 (com DT, ablação) e v2 (estado original)
for v in v4 v3 v2; do
  python3 sem_dt/treinar.py --obs-version $v --timesteps 200000 --seeds 42 43
done

# 3) avaliação completa
python3 sem_dt/avaliar.py \
  --regimes estacionario patamares markov choque \
  --seeds 1 2 3 4 5 6 7 8 9 10 \
  --politicas estatico:60 reativa dt dt:50 dt_informado:50 \
              "agente:sem_dt/modelos/dqn_sem_dt_v4_seed42.zip:v4" \
              "agente:sem_dt/modelos/dqn_sem_dt_v3_seed42.zip:v3" \
              "agente:sem_dt/modelos/dqn_sem_dt_v2_seed42.zip:v2" \
  --referencia dt
```

### Treino orientado a SLA e cauda (sem DT)

O perfil `servico` já implementado no ambiente define alvo de SLA de 95%,
penaliza P95 acima de 80 minutos e mantém custo explícito para frota/aluguel.
Passe-o ao treinador para que tanto o treino quanto a seleção do melhor
checkpoint usem a mesma recompensa. A validação percorre os quatro regimes
(incluindo `markov` e `choque`); use seeds de teste separadas na avaliação:

```bash
python3 sem_dt/treinar.py --algo qrdqn --obs-version v4 \
  --reward-profile servico --timesteps 200000 \
  --seeds 42 43 44 45 46 \
  --regimes-treino estacionario patamares \
  --regimes-validacao estacionario patamares markov choque \
  --eval-episodes 4 \
  --out-dir sem_dt/modelos/servico
```

`legacy` preserva a recompensa histórica. Também é possível fornecer um JSON
com pesos de `RewardProfile`; as saídas recebem um identificador derivado do
perfil, e os metadados `config_*.json` registram todos os pesos. Isso torna o
experimento reproduzível, mas não garante por si só melhora: compare SLA,
P95, frota e aluguel no mesmo conjunto de seeds de teste.

Reprodução mínima do experimento (2 seeds, 2 regimes, sem agentes):

```bash
python3 sem_dt/avaliar.py --regimes estacionario markov --seeds 1 2 \
  --politicas estatico:60 reativa dt dt:50 dt_informado:50
```

## 8. Saídas

- `resultados/RELATORIO.md` — protocolo, tabelas por regime, **degradação ao
  mudar de regime**, diferenças pareadas com IC 95%, oráculo, regret e leitura
  automática dos números;
- `resultados/resumo_por_regime.csv`, `resumo_geral.csv`,
  `degradacao_por_regime.csv`, `comparacao_vs_dt.csv`,
  `regret_vs_oraculo.csv`, `oraculo_frota_fixa.csv`, `sintonia_reativa.csv`,
  `politicas_<execucao>.csv`, `regimes.csv`, `verificacao.csv`;
- `resultados/figuras/regimes_demanda.png` — AD ao longo do tempo, com as
  janelas críticas destacadas;
- `resultados/figuras/comparacao_regimes.png` — frota comprometida e fila
  médias por política, um painel por regime.

## 9. Resultados desta execução

Configuração: 4 regimes × 10 seeds de teste (1–10), agentes treinados em
`estacionario` + `patamares` (seeds 42/43, 200 mil passos, DQN). Todos os
números abaixo estão em `resultados/RELATORIO.md` e nos CSVs correspondentes.

### 9.1 Média nos quatro regimes

| Política | SLA % | MMT (min) | P95 (min) | Frota média | Fila média | Aluguel (drone·h) |
|---|---|---|---|---|---|---|
| Estático 60 | 56,9 | 78,71 | 153,92 | 60,0 | 48,67 | 0,0 |
| `DT` (meta 40 min) | **90,3** | **41,63** | 96,17 | 72,6 | 0,20 | 251,9 |
| `DT@50min` (SPN ativa) | 80,0 | 54,13 | 115,16 | 65,0 | 16,47 | 100,9 |
| `DT_informado@50min` | 89,1 | 44,08 | 99,34 | 68,5 | 3,44 | 170,3 |
| Reativa (sem modelo) | 89,7 | 43,25 | 97,55 | 68,7 | 2,58 | 173,6 |
| Agente v2 (11 dims) | 89,6 | 43,07 | 97,44 | 69,8 | 2,20 | 195,1 |
| Agente v3 (30 dims, com DT) | 89,7 | 43,27 | 97,14 | 68,8 | 2,57 | 175,7 |
| Agente v4 (28 dims, sem DT) | 89,9 | 42,60 | 96,60 | 69,6 | 1,62 | 191,2 |
| Agente v4, seed 43 | 90,3 | 42,07 | 95,89 | 69,8 | 0,93 | 196,6 |

### 9.2 O resultado central: valor do modelo vs. estrutura de controle

A tabela de degradação (`§3` do relatório) ordena as políticas pela **amplitude
de SLA entre regimes** — quanto o serviço piora quando a demanda deixa de ser a
que o controlador assumiu:

| Política | SLA estac. | SLA patam. | SLA markov | SLA choque | Amplitude |
|---|---|---|---|---|---|
| Reativa | 89,8 | 89,6 | 89,7 | 89,6 | **0,20 p.p.** |
| `DT` (SPN inerte) | 90,5 | 90,3 | 90,1 | 90,5 | 0,38 p.p. |
| Agente v4 (seed 43) | 90,1 | 90,6 | 89,8 | 90,7 | 0,86 p.p. |
| Agente v3 | 89,6 | 89,2 | 90,1 | 90,1 | 0,88 p.p. |
| `DT_informado@50min` | 89,0 | 89,4 | 88,4 | 89,4 | 1,03 p.p. |
| `DT@50min` | 89,0 | **78,0** | **70,7** | **82,3** | **18,34 p.p.** |
| Estático 60 | 66,9 | 71,5 | 52,2 | 37,1 | 34,40 p.p. |

`DT@50min` e `DT_informado@50min` são **o mesmo controlador** (mesma busca
binária, mesma regra de ociosos, mesma meta). A única diferença é que o
segundo recebe o AD verdadeiro do regime. A distância entre as duas linhas é,
portanto, a medida direta do valor do **modelo de demanda**:

- em `markov`, 70,7% vs. 88,4% de SLA — **+17,7 p.p.** que existem só porque o
  controlador sabia a demanda;
- em `patamares`, 78,0% vs. 89,4% — +11,4 p.p.;
- no regret frente ao oráculo de frota fixa, o `DT@50min` perde 19,7 p.p. em
  `markov`, contra 2,0 p.p. do `DT_informado@50min`.

### 9.3 Por que o `DT` do projeto parece imbatível

O `DT` com a meta de 40 min tem amplitude de apenas 0,38 p.p. — mas, como
mostra o §1, sua etapa SPN **nunca escolhe frota**: a busca binária devolve
`fleet_max` em qualquer regime. O que resta é uma regra de fila:

> fila > 0 → frota máxima; fila = 0 → devolve ociosos acima da reserva.

Essa regra não depende de nenhum modelo de demanda, e é exatamente por isso que
ela é robusta. O bom desempenho histórico do DT não é evidência de que o
*método* (SPN + busca binária) funciona; é evidência de que a *regra de fila*
funciona. É uma distinção que o artigo precisa fazer explicitamente.

### 9.4 O que a IA acrescenta (e o que não acrescenta)

**Não acrescenta** usar o DT como entrada: o agente v4 (28 dims, sem DT) tem
desempenho equivalente ao v3 (30 dims, com recomendação do DT e gap) e ao v2
(11 dims) — todos entre 89,6% e 89,9% de SLA. As duas dimensões do DT não
carregavam informação que o agente não pudesse obter do estado.

**Acrescenta** um ponto melhor na troca frota × serviço. Frente ao `DT`
(diferenças pareadas, todos os regimes):

| Política | ΔSLA (p.p.) | ΔMMT (min) | Δfrota | Aluguel vs. DT |
|---|---|---|---|---|
| Agente v4, seed 43 | **−0,04** (IC ±0,28) | +0,43 | **−2,76** | −22% |
| Agente v4, seed 42 | −0,43 (IC ±0,36) | +0,97 | −3,03 | −24% |
| Agente v3 | −0,61 | +1,64 | −3,81 | −30% |
| Reativa | −0,66 | +1,62 | −3,92 | −31% |
| `DT@50min` | −10,34 | +12,49 | −7,55 | −60% |

O agente v4 (seed 43) é **estatisticamente indistinguível do DT em SLA**
(IC contém zero), com 2,8 drones menos na frota média e 22% menos aluguel — em
todos os quatro regimes, inclusive nos dois que ele nunca viu no treino. A
Reativa chega a um ponto parecido sem treino nenhum: 89,7% de SLA e a menor
amplitude de todas (0,20 p.p.), com fila média seis vezes maior que a do DT
(2,58 vs. 0,20).

### 9.5 Resposta à pergunta do projeto

1. **O DT é dispensável?** Para *esta* meta de MMT (40 min), sim: o baseline é
   uma regra de fila, e uma reativa sintonizada empata em SLA usando 3,9 drones
   menos. Mas a regra de fila é boa — não é um espantalho.
2. **O que o DT tem que a IA não tem?** Um modelo de demanda. Quando a etapa
   SPN é ativada (`dt:50`), é esse modelo que sustenta o desempenho — e ele
   falha justamente quando o regime muda.
3. **O que a IA tem que o DT não tem?** Um controlador que não depende de
   premissa de regime e que ao mesmo tempo mantém fila baixa (a reativa também
   é robusta, mas acumula fila 6× maior).

## 10. Limitações (declaradas, não escondidas)

- **Ambiente emulado.** As conclusões valem primeiro para o `DroneSimCore`, que
  é validado contra os CSVs do Java mas não é o Java. Nada aqui altera o
  simulador original.
- **Regimes sintéticos.** `markov` e `choque` são construções documentadas, não
  dados reais de operação. Servem para testar a premissa do DT, não para prever
  demanda real.
- **Oráculo hindsight.** O oráculo de frota fixa escolhe a melhor frota depois
  de ver os resultados; ele é otimista e não é uma política executável.
- **Duas seeds de treino para o v4 e apenas uma para v3/v2** nos números de
  resultado. As duas seeds do v4 diferem em 0,4 p.p. de SLA, o que já indica a
  ordem de grandeza da variabilidade de treino; quantificar isso com
  rigor pede 5 seeds por configuração (como em `experiment_rl.py`).
- **Meta de SLA de 90%** é declarada a priori para a sintonia e o oráculo; com
  outra meta, a reativa e o oráculo mudam de escolha.
- **Nada aqui prova que RL supera o DT.** O que se testa é outra coisa: se o
  controlador continua funcionando quando a premissa do DT deixa de valer, e
  quanto da vantagem do DT vinha do modelo de demanda.

## 11. Como isso conversa com o artigo

O texto atual conclui que "não há superioridade isolada de um algoritmo". Este
pacote acrescenta a frase que falta: **a vantagem do DT é condicional à
premissa de demanda que ele assume**. O experimento produz três afirmações
verificáveis:

1. com a meta de 40 min, a etapa SPN do DT é inerte (o baseline é uma regra de
   fila) — §1 e `verificacao.csv`;
2. quando a etapa SPN é ativada e o regime de demanda muda, o DT com o modelo
   errado perde serviço, enquanto a mesma estrutura com o modelo correto não
   perde — tabela de degradação;
3. um controlador sem modelo e sem treino (`reativa`) não perde serviço ao
   trocar de regime, ao custo de mais fila — tabela de degradação e diferenças
   pareadas.

As três se sustentaram nos números da §9, com uma ressalva importante: a
terceira (robustez da reativa) vem acompanhada de fila média 6× maior, então
"não perde serviço" não significa "é equivalente" — e é por isso que o agente
v4 apareceu como o ponto mais interessante da tabela. O próximo passo deixa de
ser "mais um algoritmo" e passa a ser uma tese sobre **quando um gêmeo digital
estacionário é dispensável**.
