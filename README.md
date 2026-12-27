# session-recommender

**Do notebook ao pacote pronto para produção:** um recomendador por sessão para e-commerce, com três objetivos (clicks, carts e
orders), construído sobre os dados da competição [OTTO](https://www.kaggle.com/competitions/otto-recommender-system) do Kaggle.

"Pronto para produção" quer dizer: pacote testado, configuração validada, API, container, publicação de versões e teste A/B.
**Não há deploy num servidor nem tráfego real**, e o que falta está em [Limites e próximos passos](#limites-e-próximos-passos).

## Índice

1. [O problema](#o-problema)
2. [Resultados](#resultados)
3. [Do notebook ao pacote](#do-notebook-ao-pacote)
4. [Arquitetura](#arquitetura)
5. [Como rodar](#como-rodar)
6. [Paridade com os notebooks](#paridade-com-os-notebooks)
7. [Teste A/B e publicação de versões](#teste-ab-e-publicação-de-versões)
8. [Decisões](#decisões)
9. [Escala](#escala)
10. [Limites e próximos passos](#limites-e-próximos-passos)
11. [Dados e licença](#dados-e-licença)

## O problema

Dada a sequência de eventos de uma sessão (cliques, itens no carrinho, pedidos), prever 20 itens para cada tipo de evento que vem
depois. São 216,7 milhões de eventos de treino, 12,9 milhões de sessões e 1,86 milhão de itens, de quatro semanas de 2022.

Métrica: Recall@20 ponderado (0,10 clicks + 0,30 carts + 0,60 orders). A validação local usa a última semana do treino, com o mesmo
protocolo de truncamento e rótulos do [script oficial](https://github.com/otto-de/recsys-dataset/blob/main/src/testset.py)
(1.783.737 sessões). Os rankers treinam numa metade da validação e são medidos na outra (891.524 sessões). Nada foi submetido ao Kaggle.

## Resultados

| Versão | O que mudou | Validação inteira | Metade de avaliação | No pacote |
|---|---|---|---|---|
| Baseline (B2) | histórico da sessão por recência e tipo + populares | 0,4829 | 0,4831 | não |
| V1 | + 3 matrizes de co-visitação e regras | 0,5638 | não medido | sim |
| V1.1 | + matriz de compra para frente e decaimento de 1 h em clicks | 0,5670 | 0,5678 | sim |
| V2 | + ranker LightGBM `lambdarank` por tipo, 30 features | não se aplica | 0,5754 | sim |
| V2.1 | + 14 features de conversão do item e de sessão × item | não se aplica | **0,5790** | **não**, só no notebook 05 |

Ganhos com intervalo de 95% (bootstrap pareado): V1.1 sobre V1, +0,0031 (+0,0029 a +0,0034); V2 sobre V1.1, +0,0076
(+0,0070 a +0,0081); V2.1 sobre V2, +0,0035 (+0,0031 a +0,0039), repetido com três sementes.

![Recall@20 por variante no notebook 01](assets/06_baselines.png)

## Do notebook ao pacote

| No notebook | No pacote | Onde ver |
|---|---|---|
| células em sequência | um comando por etapa | [`cli.py`](src/session_recommender/cli.py) |
| parâmetros no topo do código | YAML validado com Pydantic v2 (parte deles ainda está no código) | [`configs/`](configs/), [`config.py`](src/session_recommender/config.py) |
| tabelas sem contrato | schema conferido na entrada e na saída | [`schema.py`](src/session_recommender/schema.py) |
| "a nota subiu" | aprovação só com o intervalo do ganho acima de zero | [`evaluate.py`](src/session_recommender/evaluate.py) |
| "no meu notebook funciona" | testes e paridade com os dados reais | [`tests/`](tests/), [`parity/`](parity/) |
| parquets soltos | versão publicada, com volta atrás | [`store.py`](src/session_recommender/store.py) |
| previsão em lote | a mesma função `recommend` no lote e na API | [`recommend.py`](src/session_recommender/recommend.py), [`api.py`](src/session_recommender/api.py) |
| adotar a melhor nota | teste A/B com regra escrita antes | [`experiment.py`](src/session_recommender/experiment.py) |

Os cinco notebooks, na ordem em que o modelo evoluiu:

| Etapa | Nota | O que ensinou | Por que levou à próxima |
|---|---|---|---|
| [01 · EDA e baseline](notebooks/executados/01_eda_baseline.ipynb) | 0,4829 | popularidade pura dá 0,011; o histórico da sessão faz quase tudo | o teto do histórico é 0,484: faltavam itens de fora da sessão |
| [02 · V1, co-visitação](notebooks/executados/02_covisitation.ipynb) | 0,5638 | o maior ganho está nas sessões de 1 evento (0,352 → 0,516) | várias escolhas das matrizes ainda não tinham sido testadas |
| [03 · V1.1, ablações](notebooks/executados/03_ablacoes.ipynb) | 0,5670 | uma fonte nova de candidatos rende mais que ajustar uma existente | 40 vizinhos pioram as regras, mas sobem o teto: faltava saber ordenar |
| [04 · V2, ranker](notebooks/executados/04_ranker.ipynb) | 0,5754 na metade de avaliação (V1.1: 0,5678) | para carts e orders, o sinal está em quando o item foi visto | a maior folga até o teto estava em orders: valia dizer ao modelo quais itens convertem |
| [05 · V2.1, conversão](notebooks/executados/05_conversao.ipynb) | 0,5790 na metade de avaliação | a conversão passada do item ajuda carts e orders; os sinais novos de sessão × item, sozinhos, não | a folga que resta está em orders (0,017) e carts (0,015): faltam candidatos melhores |

**O desvio no caminho.** A primeira rodada do 02 ao 04 usou matrizes com o bug das sessões curtas. A V1 marcava 0,5534, uns 0,011
abaixo do valor relatado pela [referência](https://www.kaggle.com/code/cdeotte/candidate-rerank-model-lb-0-575) (0,5647), sem
explicação. Corrigida, marca 0,5638, a 0,001 dela. As decisões das ablações e do ranker foram as mesmas nas duas rodadas.

**As quatro ablações do notebook 03**, com a regra de decisão escrita antes (intervalo de 95% do ganho todo acima de zero):

| Mudança | Ganho sobre a V1 | Decisão | O que ficou |
|---|---|---|---|
| Matriz "vi X, depois comprei Y" | +0,0030 | adotada | a maior contribuição, com ~1,5 min de cálculo |
| Decaimento de 1 h em clicks | +0,0001 | adotada | passa na regra, mas o efeito é mínimo |
| Duplicata como na referência | −0,0018 | **não passou** | nossa regra é melhor |
| 40 vizinhos em vez de 15–20 | −0,0007 | **não passou** nas regras | subiu o teto com 100 candidatos de 0,611 para 0,633 e foi aproveitada no ranker |

**As features do notebook 05**, medidas contra a V2. A regra, também escrita antes, valia para a V2.1: intervalo acima de zero, e ganho
em carts e orders com as três sementes.

| Grupo | carts | orders | O que ficou |
|---|---|---|---|
| A · conversão do item nas semanas anteriores | +0,0037 | +0,0027 | quase todo o ganho em carts e orders |
| B · sessão × item (permanência, visitas, último tipo) | +0,0003 | −0,0002 | intervalos cruzam zero |
| **V2.1 · A + B** | +0,0038 | +0,0029 | adotada; em clicks, +0,0070, sem separar A de B e com uma semente só |

Para carts e orders, uma versão só com o grupo A seria mais simples e daria quase a mesma nota.

![Ganho das features de conversão](assets/v21_01_ganhos.png)

**Um bug que passou pelas conferências.** A primeira rodada dos notebooks 02 a 04 montou as matrizes só com sessões de 30 eventos
ou mais, por uma subtração em inteiro sem sinal. A V1 marcava 0,5534, cerca de 0,011 abaixo da
[referência pública](https://www.kaggle.com/code/cdeotte/candidate-rerank-model-lb-0-575) (0,5647). Corrigido, marca 0,5638. As
decisões das ablações e do ranker foram as mesmas nas duas rodadas. O código-fonte dos notebooks está em [`notebooks/`](notebooks/)
e as execuções, com gráficos, em [`notebooks/executados/`](notebooks/executados/).

## Arquitetura

```mermaid
flowchart TD
    A["Eventos de sessão<br/>216,7 M no treino"] --> B["ingest<br/>JSON em blocos → Parquet"]
    B --> C["split<br/>última semana, protocolo oficial"]
    C --> D["build<br/>matrizes de co-visitação + populares"]
    D --> E["train<br/>ranker, só na V2"]
    D --> F["evaluate<br/>ganha da referência?"]
    E --> F
    F -->|aprovada| G["publish<br/>uma pessoa decide"]
    G --> H["serve<br/>API com divisão A/B"]
    H --> I["analyze<br/>adotar ou manter"]
```

| Módulo em `src/session_recommender/` | Responsabilidade |
|---|---|
| `ingest.py`, `split.py` | ler o arquivo original, separar validação e rótulos |
| `covisitation.py`, `candidates.py` | matrizes e listas de candidatos |
| `features.py`, `ranker.py` | features e LightGBM da V2 |
| `recommend.py` | a recomendação, usada pelo lote e pela API |
| `evaluate.py` | Recall@20 e bootstrap pareado |
| `store.py` | artefatos, versões e publicação |
| `api.py`, `experiment.py`, `replay.py` | serviço, teste A/B e tráfego simulado |
| `config.py`, `schema.py`, `cli.py` | contratos e linha de comando |

A linha de comando diz **o que rodar**; o YAML diz **qual modelo**.

## Como rodar

Precisa de [uv](https://docs.astral.sh/uv/) e do `train.jsonl` da competição.

```bash
uv sync
uv run pytest
```

Os testes usam dados sintéticos. No macOS, o LightGBM precisa do `libomp` (`brew install libomp`).

Do dado bruto até a V1.1 no ar. Com os dados reais, reserve uma máquina com mais de 32 GB de memória: o `build` do pacote chegou a 30,5 GB
([tempo e memória por comando](#paridade-com-os-notebooks)).

```bash
uv run session-recommender ingest data/raw/train.jsonl
uv run session-recommender split
uv run session-recommender build configs/v1.yaml --scope validation
uv run session-recommender build configs/v1_1.yaml --scope validation
uv run session-recommender evaluate v1_1 --reference v1
uv run session-recommender build configs/v1_1.yaml --scope full
uv run session-recommender publish v1_1
uv run session-recommender serve
```

### Em container

A imagem roda qualquer comando do pipeline e não leva dados nem modelos, que entram como volumes:

```bash
docker build --tag session-recommender .
scripts/smoke_test.sh session-recommender    # pipeline inteiro com dados inventados, até uma resposta da API
```

```bash
docker run --publish 8000:8000 --volume "$PWD/artifacts:/app/artifacts" session-recommender
```

Numa rede com certificado próprio, passe o arquivo no build: `--secret id=ca,src=certificados.pem`.

O workflow de CI está em [`.github/workflows/ci.yml`](.github/workflows/ci.yml) e roda à mão, pela aba Actions.

## Paridade com os notebooks

Em 27/12/2026, o pacote repetiu as notas dos notebooks com o `train.jsonl` completo, num notebook privado do Kaggle (CPU, Python
3.13, polars 1.35.2, LightGBM 4.6.0). A regra de aprovação foi escrita antes da rodada. **Os seis números passaram.**

Recall@20 ponderado. A metade de avaliação é a que não treinou o ranker.

| Item | Notebook | Pacote | Regra | Resultado |
|---|---|---|---|---|
| Sessões de validação | 1.783.737 | 1.783.737 | igual | passou |
| Sessões da metade de avaliação | 891.524 | 891.524 | igual | passou |
| V1, validação inteira | 0,5638 | 0,56382 | igual nas 4 casas | passou |
| V1.1, validação inteira | 0,5670 | 0,56696 | igual nas 4 casas | passou |
| V1.1, metade de avaliação | 0,5678 | 0,56781 | igual nas 4 casas | passou |
| V2, metade de avaliação | 0,5754 | 0,57542 | diferença de até 0,0005 | passou |

Ganhos medidos pelo pacote, com intervalo de 95% (bootstrap pareado): V1.1 sobre V1, +0,0031 (+0,0029 a +0,0034);
V2 sobre V1.1, +0,0076 (+0,0071 a +0,0081).

### Tempo e memória por etapa

Pico de memória do processo de cada comando.

| Comando | Tempo | Pico de memória |
|---|---|---|
| `ingest` | 4,5 min | 9,2 GB |
| `split` | 1,0 min | 13,4 GB |
| `build v1` | 18,9 min | **30,5 GB** |
| `build v1_1` | 21,4 min | 30,3 GB |
| `build v2` | 22,3 min | 29,6 GB |
| `train v2` | 13,4 min | 14,6 GB |
| `evaluate v1_1` | 5,7 min | 9,1 GB |
| `evaluate v2` | 21,3 min | 11,8 GB |
| **Total** | **1 h 49 min** | |

**Atenção:** `build` usa quase toda a memória da máquina do Kaggle. Uma base um pouco maior já não caberia.

### Como refazer

`KAGGLE_USER=<usuario> ./parity/push.sh sample` envia o pacote como dataset privado e compara, numa amostra de 1 a cada 100 sessões,
as funções dos notebooks com as do pacote. `full` roda os comandos nos dados completos. A regra está em
[`parity/check.py`](parity/check.py).

- O `uv.lock` instala polars e LightGBM mais novos que os da rodada. O polars novo divide as metades de validação de outro jeito, e
  as notas na metade de avaliação não se repetem com `uv sync`.
- Vizinhos com o mesmo peso podem sair em outra ordem entre execuções: o resultado não é idêntico bit a bit.
- Depois da rodada, a comparação de vizinhos empatados ficou mais estrita ([`parity/compare.py`](parity/compare.py)),
  e a amostra passou de novo, com 10 de 10 testes.

## Teste A/B e publicação de versões

**O teste A/B é simulado:** não há usuários reais.

`publish` recusa uma versão que não ganhou da referência na avaliação. A V2 entra num teste A/B contra a V1.1. O
candidato que eu recomendo é a V2.1, mas ela ainda não está no pacote:

```bash
uv run session-recommender build configs/v2.yaml --scope validation
uv run session-recommender train v2
uv run session-recommender evaluate v2 --reference v1_1
uv run session-recommender build configs/v2.yaml --scope full
uv run session-recommender publish v2 --experiment configs/ab_v1_1_vs_v2.yaml
uv run session-recommender serve      # reinicie a API para ela ler o teste
uv run session-recommender replay     # em outro terminal: tráfego simulado
uv run session-recommender analyze
uv run session-recommender end-experiment --adopt   # ou --keep-control
```

O tráfego simulado prova que a divisão, o registro e a análise funcionam. Ele não mede efeito em vendas, porque essas pessoas nunca viram as nossas listas.

## Decisões

**Eu publicaria primeiro a V1.1 (co-visitação + regras)**, e testaria o ranker V2.1 contra ela num teste A/B.
A V1.1 traz cerca de 88% do ganho total sobre o baseline (+0,085 de +0,096, nas mesmas 891.524 sessões), precisa de um pipeline
só, e cada recomendação tem explicação ("quem viu X também comprou Y"). O ranker é claramente melhor na validação, mas ainda não
há medida de que a diferença pague um segundo pipeline.

Refiz essa escolha com os números corrigidos. A ordem não mudou, mas o candidato do teste passou a ser a V2.1: ela ganha +0,011
da V1.1, contra +0,008 da V2, com a mesma estrutura.

### O que cada modelo entrega e o que custa

| | B2 · histórico | V1.1 · regras | V2 · ranker | V2.1 · ranker + conversão |
|---|---|---|---|---|
| Recall@20, metade de avaliação | 0,4831 | 0,5678 | 0,5754 | **0,5790** |
| Preparar | contar os itens populares | ~21 min: 4 matrizes | V1.1 + ~13 min de features e treino | V1.1 + ~16 min |
| Prever, por 1 milhão de sessões | ~14 s | ~84 s | ~25 min (inclui a lista da V1.1) | não medido em separado |
| Uma sessão por vez, p50 / p95 | 2,4 / 3,1 ms | 15,8 / 18,1 ms | 57,6 / 67,2 ms | não medido |
| Artefatos carregados | listas de populares | 1,15 GB de matrizes | 2,18 GB de matrizes + ~0,02 GB | os da V2 + tabela de conversão por item |
| O que manter | uma lista de populares | 4 matrizes e as regras | tudo da V1.1, 30 features e 3 modelos | tudo da V2 e mais 14 features |

- **Os tempos em lote** são de 4 CPUs do Kaggle, normalizados a partir de runs de 0,9 a 1,8 milhão de sessões. Incluem um pouco de
  trabalho extra, como calcular as métricas.
- **O tempo por sessão é uma aproximação**, medida em 1.000 sessões, uma de cada vez, com as matrizes em memória. Não inclui
  rede nem pedidos simultâneos. As listas saíram iguais às do lote.
- **O ranker V2 é ~18× mais lento que as regras em lote, mas ~4× por sessão.** A explicação provável: em lote, o custo fixo de cada
  consulta se divide entre milhares de sessões. No lote do V2, 71% do tempo medido é o LightGBM.
- **O tamanho dos artefatos não é a memória do serviço.** O pico do processo inteiro, com os dados carregados, foi de 26,9 GB no
  notebook 02, 25,7 no 03, 18,6 no 04 e 21,4 no 05.

### O ganho do ranker vale o custo?

Em cada 1.000 itens que a métrica conta como certos, quantos a mais aparecem entre as 20 recomendações (tudo na metade de avaliação):

| Troca | clicks | carts | orders | Custo a mais |
|---|---|---|---|---|
| B2 → V1.1 | +194 | +99 | +59 | construir e atualizar as matrizes |
| V1.1 → V2 | +12 | +12 | +5 | previsão ~18× mais lenta em lote, treino, 30 features |
| V2 → V2.1 | +7 | +4 | +3 | uma tabela de conversão por item e 14 features |

A primeira troca se paga fácil. As do ranker dependem do volume: da V1.1 para a V2.1 são 7 pedidos a mais por 1.000, muito para uma
loja grande e pouco para uma pequena. Há também um custo que não aparece no relógio: o ranker **não substitui** as regras. Ele usa a
lista delas como feature, então um erro nas matrizes atinge os dois.

### A escolha por cenário

| Cenário | Escolha | Motivo |
|---|---|---|
| Primeira versão ou equipe pequena | **V1.1** | maior parte do ganho, fácil de depurar |
| Listas geradas em lote (e-mail, vitrine noturna) com muito volume | **V2.1** | a V2 leva ~25 min por milhão de sessões; a V2.1 deve levar um pouco mais, o que cabe numa rotina noturna |
| Resposta em tempo real | **V1.1** primeiro | ~18 ms de cálculo no p95, contra ~67 ms da V2. O ranker não está descartado: depende da meta e de medir na API |
| Plano B, se as matrizes falharem | **B2** | só precisa do histórico da sessão |

### Limitações e onde cada um falha

Nota por número de eventos visíveis na sessão, com os quatro modelos na metade de avaliação:

| Eventos visíveis | B2 | V1.1 | V2 | V2.1 |
|---|---|---|---|---|
| 1 | 0,348 | 0,522 | 0,532 | 0,535 |
| 2–3 | 0,476 | 0,596 | 0,605 | 0,609 |
| 4–7 | 0,485 | 0,572 | 0,582 | 0,586 |
| 8–15 | 0,495 | 0,548 | 0,559 | 0,562 |
| 16+ | 0,524 | 0,538 | 0,545 | 0,548 |

- **B2** só recomenda o que a pessoa já viu e completa com populares. Falha mais em sessões de 1 evento, que são 45% do total.
- **V1.1** ajuda pouco nas sessões longas (+0,015 sobre o B2 com 16 ou mais eventos): com 20 ou mais itens únicos, a regra só
  reordena o histórico.
- **V2 e V2.1** ganham em todos os tamanhos na nota ponderada. Só ordenam o que as matrizes trazem: o teto dos candidatos é 0,617,
  e a V2.1 fecha ~23% da distância entre a V1.1 e ele (a V2, ~15%). Foram treinados em uma amostra, sem ajuste de hiperparâmetros.

Recall por tipo **e** tamanho, na mesma metade (B2 / V1.1 / V2 / V2.1):

| Eventos visíveis | clicks | carts | orders |
|---|---|---|---|
| 1 | 0,271 / 0,524 / 0,526 / 0,533 | 0,354 / 0,521 / 0,531 / 0,535 | 0,357 / 0,522 / 0,533 / 0,536 |
| 2–3 | 0,357 / 0,541 / 0,558 / 0,565 | 0,369 / 0,508 / 0,519 / 0,524 | 0,549 / 0,650 / 0,656 / 0,660 |
| 4–7 | 0,377 / 0,517 / 0,538 / 0,545 | 0,315 / 0,422 / 0,436 / 0,439 | 0,588 / 0,657 / 0,662 / 0,666 |
| 8–15 | 0,396 / 0,481 / 0,508 / 0,514 | 0,277 / 0,346 / 0,360 / 0,363 | 0,621 / 0,660 / 0,666 / 0,669 |
| 16+ | 0,408 / 0,435 / 0,472 / 0,475 | 0,247 / 0,265 / 0,277 / 0,280 | 0,681 / 0,692 / 0,691 / 0,694 |

- **Carts em sessões longas é o ponto fraco de todos**: o melhor resultado com 16 ou mais eventos é 0,280.
- **Em orders de sessões longas o ranker quase não ajuda** (0,692 na V1.1, 0,691 na V2 e 0,694 na V2.1, sem intervalo de confiança
  para esse corte). É o tipo que mais pesa na nota, e ali até o B2 chega perto.
- **O ganho do ranker em clicks cresce com o histórico**: a V2.1 ganha +0,009 da V1.1 com 1 evento e +0,039 com 16 ou mais.

**Limites da avaliação, que valem para todos:**

- As matrizes e a lista de populares usam eventos visíveis da **própria semana avaliada**, inclusive posteriores à sessão
  prevista. É o protocolo da competição; no uso real esse futuro não existe, e a nota pode ser menor.
- A mesma metade de avaliação serviu para decidir a V2 e a V2.1. Os intervalos ficam longe de zero, mas uma terceira amostra,
  nunca usada, seria a prova mais limpa.
- Itens que não aparecem no treino saem da validação. O desempenho com **produto novo** não foi medido, e a co-visitação
  não tem como recomendar um item sem histórico.
- Recall mede se o item que a pessoa escolheu estava na lista. Não mede se a recomendação **causou** a compra.
- É uma loja só, em cinco semanas de 2022, sem dados de pessoas: não dá para avaliar diferenças entre grupos de clientes.

### Viés de popularidade

Medido nas listas de B2, V1.1 e V2 para as mesmas 891.524 sessões de avaliação; a V2.1 não foi medida. "Mais populares" são os
18.556 itens (1% do catálogo) com mais eventos visíveis na semana; eles concentram 42,2% dos eventos.

| | B2 | V1.1 | V2 |
|---|---|---|---|
| Recomendações que vão para o 1% mais popular | 92% | 50% (clicks) · 49% (carts e orders) | 48% (clicks) · 45% (carts e orders) |
| Vagas ocupadas pelos 20 itens mais recomendados | 86% | 1,6% (clicks) · 2,9% (carts e orders) | 1,5% a 1,6% |
| Catálogo que aparece em alguma lista, por tipo | 32% | 54% (clicks) · 52% (carts e orders) | 54% a 55% |

- **No B2, 86% das vagas são os mesmos 20 itens.** A nota vem do histórico; o resto da lista é igual para quase todos.
- **A V1.1 reduz muito o viés, e o V2 reduz mais um pouco.** Nenhum o elimina: os dois ainda recomendam o 1% mais popular
  mais do que as pessoas interagem com ele. Como cada recomendação gera novos cliques, isso pode se reforçar com o tempo.

### O que observar depois de publicar

| Sinal | Por que importa |
|---|---|
| Recall por tipo e por tamanho de sessão, com os rótulos do dia seguinte | a média esconde quedas em sessões de 1 evento ou em carts |
| Idade das matrizes e fração de itens vistos sem nenhum vizinho | catálogo novo ou matriz velha derruba as regras e o ranker juntos |
| Fração das vagas preenchidas com populares | mostra quando o modelo está sem candidatos |
| Fatia do 1% mais popular e cobertura do catálogo | detecta a popularidade se reforçando |
| Distribuição das features e diferença entre o ranker e a V1.1 (só com ranker) | detecta mudança nos dados; se a diferença sumir, o ranker perdeu a razão de existir |
| Latência p95 e taxa de erro | a única referência é o tempo de cálculo por sessão (~18 ms na V1.1, ~67 ms na V2), sem rede nem carga |

### O que me faria mudar de ideia

- **Para o ranker V2.1:** um teste A/B com ganho em pedidos maior que o custo de manter o segundo pipeline, e latência p95 dentro
  da meta. A meta e o ganho mínimo precisam ser definidos antes do teste.
- **Para o ranker, sem A/B:** um ganho offline bem maior. As features de conversão levaram a vantagem de +0,008 para +0,011, o que
  melhora o candidato, mas não muda a ordem. Eu não tinha escrito antes qual ganho bastaria; é um julgamento.
- **De volta ao B2:** se, com matrizes feitas só com dados do passado, a vantagem da V1.1 encolher muito.

**O que continua sem medida:** latência com API e pedidos simultâneos, tempo e popularidade da V2.1, matrizes feitas só com dados
do passado, produtos novos e o efeito causal sobre as compras.

### O que não testei

Não testei embeddings de itens nem modelos sequenciais. Soluções públicas que foram mais longe na OTTO juntaram similaridade de
embeddings aos candidatos da co-visitação (a [do 3º lugar](https://github.com/cdeotte/Kaggle-OTTO-Comp) usa um XGBoost por alvo e
rodou em 20 CPUs, 256 GB de RAM e GPU). Seria o próximo experimento: mais uma fonte de candidatos, julgada pelo teto dos candidatos
e pela mesma regra de decisão.

### O que decidiria numa loja

Não há dados para afirmar ganho de venda. Antes de um teste A/B, faltam definir o menor ganho que paga um segundo pipeline e a meta de
latência. Do lado do custo: cada réplica da API carrega as matrizes (~2 GB na V2), e refazer uma versão leva ~20 min em 4 CPUs.

## Escala

Estudo de 27/12/2026. **Nada desta seção foi implementado ou medido em Spark.** Os volumes de hoje são medidos; os de 100 GB e 1 TB e os
tamanhos de cluster são estimativas, para serem testadas.

### O que observamos

| Medido | Valor |
|---|---|
| Dados brutos (`train.jsonl`) | 11,3 GB, 216,7 milhões de eventos |
| Eventos que entram nas matrizes (30 últimos por sessão) | 114,6 milhões |
| Pares brutos por cruzamento de janela de 24 h (limite superior) | 2,15 bilhões |
| Linhas das 4 matrizes, com 40 vizinhos (run do notebook) | ~156 milhões |
| `build` de uma versão no pacote | ~20 min, pico de 30,5 GB |
| Máquina do Kaggle | 4 CPUs, 33,7 GB |

O gargalo é o cruzamento dos eventos de cada sessão entre si. Ele está no limite da memória com 11 GB de entrada: **o desenho de
hoje não escala numa máquina só.** O corte de 30 eventos limita cada sessão a 900 pares, então o custo cresce em linha com o número
de sessões, e não com o quadrado delas.

### Antes de qualquer cluster

1. **Um cruzamento para várias matrizes.** `clicks` e `carts_orders` usam os mesmos eventos e a mesma janela; `buy_forward` é um
   recorte deles. Hoje cada matriz refaz o cruzamento.
2. **Reaproveitar matrizes entre versões.** V1, V1.1 e V2 recalculam configurações iguais.
3. **Gravar cada partição em disco** e usar mais partições de item (hoje 6; o notebook usava 12).

### Como particionar

| Camada | Conteúdo | Partição | Organização dentro da partição |
|---|---|---|---|
| Bruta | eventos como chegam | data do evento | nenhuma |
| Eventos | tipados e validados (Parquet ou Delta) | data do evento | por `session_id` |
| Matrizes | `item_id, neighbor_id, weight, rank` | matriz e versão | por `item_id` |

- **Não particionar por `session_id` nem por `item_id`:** são milhões de valores e gerariam milhões de arquivos pequenos. Eles
  servem para agrupar (clustering ou bucketing).
- **Arquivos de 128 MB a 1 GB.**
- **Cuidado com o processamento diário.** Na OTTO, uma sessão é o histórico de uma pessoa ao longo de semanas. Somar votos dia a dia
  contaria o mesmo par duas vezes e erraria o corte dos 30 últimos eventos. Comece recalculando a janela inteira; só passe a
  incremental se o custo exigir, comparando com o cálculo completo.

### Como consumir com Spark

```python
events = spark.read.table("events").where(col("event_date").between(start, end))
tail = events.withColumn("from_end", row_number().over(by_session_newest_first)).where("from_end <= 30")
pairs = tail.repartition(n, "session_id").alias("a").join(tail.alias("b"), "session_id").where(pair_condition)
votes = pairs.groupBy("session_id", "item_id", "neighbor_id").agg(max("weight"))  # um voto por sessão
scores = votes.groupBy("item_id", "neighbor_id").agg(sum("weight"))
matrix = scores.withColumn("rank", row_number().over(by_item_weight_then_neighbor)).where("rank <= 40")
```

- Ligar o Adaptive Query Execution, com o tratamento de junção desbalanceada.
- Mirar partições de embaralhamento de 128 a 256 MB.
- Itens muito populares concentram linhas no corte dos 40: medir o desbalanceamento e, se preciso, cortar em duas etapas.
- Desempatar por `neighbor_id`, como hoje, e **provar a paridade com o pacote** com a mesma regra de [`parity/compare.py`](parity/compare.py).

### Tamanho de cluster na AWS (estimativa)

EMR ou Databricks. O disco local NVMe (família `r6id`) serve ao embaralhamento.

| Entrada bruta | Pares por cruzamento | Recomendação inicial |
|---|---|---|
| 11 GB (hoje) | 2 bilhões | **sem Spark**: uma `r6i.4xlarge` (16 vCPU, 128 GB) com o pacote atual |
| ~30 GB | ~6 bilhões | ainda uma máquina, `r6i.8xlarge` (32 vCPU, 256 GB); Spark se a janela for crescer |
| ~100 GB | ~19 bilhões | Spark: 4 a 8 `r6id.4xlarge` (16 vCPU, 128 GB, NVMe), driver `r6i.2xlarge` |
| ~1 TB | ~190 bilhões | Spark: 16 a 32 `r6id.4xlarge`, com escala automática e milhares de partições |

A conta dos pares supõe o mesmo perfil de sessão de hoje. Preço e tempo não estão aqui porque não foram medidos: rodar 10 GB e
100 GB, medir embaralhamento, disco e tempo, e então extrapolar.

### Base de consumo

Hoje a API carrega as matrizes inteiras em memória (cerca de 2 GB), e cada réplica guarda a sua cópia. Isso cresce com o catálogo.

- **Publicar numa base chave-valor** (DynamoDB, por exemplo): chave `versão + item_id`, valor com os vizinhos das quatro matrizes.
  São cerca de 1,86 milhão de itens.
- **Cada pedido lê só os itens da sessão** (até 30), numa leitura em lote.
- **Trocar de versão** muda um ponteiro, como o `publish` já faz com arquivos; a versão anterior fica para voltar atrás.
- **Features do ranker** (popularidade e conversão por item) vão na mesma base, para treino e serviço lerem a mesma origem.

### Ordem sugerida

1. Medir o pico por matriz.
2. Cruzamento compartilhado e gravação por partição, repetindo a paridade.
3. Base de consumo para a API.
4. Spark, só quando o volume ou a janela pedirem, com paridade contra o pacote.

## Limites e próximos passos

**Antes de um deploy real**

- Não há servidor, tráfego real, autenticação nem limite de pedidos. A API deve ficar atrás de um gateway.
- A latência com API e pedidos simultâneos não foi medida.
- As pastas de artefatos são criadas com permissão 0700. No Linux, rode o container com o mesmo usuário (`--user`).
- Uma falha ao gravar o registro de exposição derruba a resposta da API.
- Parte dos parâmetros que mudam o modelo está fixa no código, como a cauda de 30 eventos por sessão.
- O ranker treina com as matrizes de validação e serve com as completas; o efeito não foi medido.

**Depois**

- Levar a V2.1 para o pacote.
- Implementar o que está em [Escala](#escala).

## Dados e licença

- Dados: [OTTO recsys-dataset](https://github.com/otto-de/recsys-dataset), licença CC BY 4.0. Eles não estão no repositório.
- Download: `kaggle datasets download -d otto/recsys-dataset`.
- Código: [Apache 2.0](LICENSE).
