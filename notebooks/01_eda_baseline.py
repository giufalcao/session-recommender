# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # OTTO: EDA e baseline com validação fiel à métrica oficial
#
# **Série OTTO, notebook 1 de 5** · anterior: nenhum, a série começa aqui · próximo: [02 · V1 co-visitação](02_covisitation.py)
#
# **Competição:** [OTTO – Multi-Objective Recommender System](https://www.kaggle.com/competitions/otto-recommender-system)
# · **Dados:** CC-BY 4.0 (OTTO GmbH & Co KG)
#
# O problema: dado o início de uma sessão de e-commerce (cliques, carrinhos e pedidos),
# prever o que a pessoa vai **clicar a seguir**, **pôr no carrinho** e **comprar** até o fim da sessão.
#
# Este notebook faz quatro coisas, nesta ordem:
#
# 1. **Ingestão eficiente.** Converte os 11,3 GB de JSON em Parquet com tipos mínimos, medindo tempo e memória.
# 2. **EDA orientada a decisões.** Cada gráfico responde a uma pergunta que muda o modelo.
# 3. **Validação local fiel.** Reproduz o protocolo dos organizadores (split temporal e truncamento aleatório),
#    verifica os rótulos e a métrica contra implementações de referência, e só então mede alguma coisa.
# 4. **Baselines com ablação.** Popularidade → histórico da sessão → histórico ponderado por tipo,
#    mais um teto teórico, que mostra quanto dá para ganhar sem olhar fora da sessão.
#
# > Princípio: nenhum número de modelo vale nada antes de a métrica e o split estarem verificados.

# %% [markdown]
# ## 0. A rubrica da competição, e o que ela implica
#
# A página *Evaluation* define a nota como uma média ponderada de Recall@20 por tipo de evento:
#
# $$\text{score} = 0.10 \cdot R_{clicks} + 0.30 \cdot R_{carts} + 0.60 \cdot R_{orders}$$
#
# $$R_{type} = \frac{\sum_i \left| \text{pred}_{i,type}^{(\le 20)} \cap \text{gt}_{i,type} \right|}{\sum_i \min(20, |\text{gt}_{i,type}|)}$$
#
# | Detalhe da regra | Consequência prática |
# |---|---|
# | Orders pesam 60%, carts 30%, clicks 10% | Um ponto de recall em orders vale 6× um ponto em clicks. A modelagem deve priorizar intenção de compra. |
# | O ground truth de **clicks** é só o **próximo** clique | Clicks é uma tarefa de *next-item*: recência domina. |
# | O ground truth de **carts/orders** é o **conjunto** de tudo que acontece até o fim da sessão | São tarefas de *conjunto*: frequência e tipo de interação importam mais que a ordem. |
# | Denominador `min(20, |gt|)` e micro-média sobre sessões | Sessões com muitos rótulos pesam mais; a nota não é a média do recall por sessão. |
# | Predições truncadas em 20 | Cada posição da lista é um recurso escasso, a ser dividido entre histórico e itens novos. |
# | Pares sessão-tipo sem rótulo não entram no denominador | Uma sessão sem pedido futuro não penaliza a lista de orders. |
#
# Submissão: `session_type,labels`, uma linha por par sessão-tipo (`12906577_orders`), até 20 `aid` separados por espaço.
# A competição encerrou em 31/01/2023; a regra de dados é CC-BY 4.0.

# %% [markdown]
# ## 1. Setup

# %%
import gc
import io
import os
import platform
import random
import time
from contextlib import contextmanager
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import polars as pl
import psutil
from IPython.display import Markdown, display

def find_data_dir() -> Path:
    """O caminho de montagem dos dados de competição mudou entre versões do Kaggle: procuro o train.jsonl."""
    if "OTTO_DATA_DIR" in os.environ:
        return Path(os.environ["OTTO_DATA_DIR"])
    hits = sorted(Path("/kaggle/input").rglob("train.jsonl"))
    assert hits, "train.jsonl não encontrado em /kaggle/input"
    return hits[0].parent


DATA_DIR = find_data_dir()
WORK_DIR = Path(os.environ.get("OTTO_WORK_DIR", "/kaggle/working"))
WORK_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
TEST_DAYS = 7      # a semana de teste do Kaggle tem 7 dias
K = 20
WEIGHTS = {"clicks": 0.10, "carts": 0.30, "orders": 0.60}
TYPES = ["clicks", "carts", "orders"]
TYPE2ID = {t: i for i, t in enumerate(TYPES)}

random.seed(SEED)
np.random.seed(SEED)
pl.Config.set_tbl_rows(20)
pl.Config.set_fmt_str_lengths(80)
pl.Config.set_thousands_separator(".")
pl.Config.set_decimal_separator(",")

print(f"Python {platform.python_version()} · polars {pl.__version__} · numpy {np.__version__}")
print(f"CPUs: {os.cpu_count()} · RAM total: {psutil.virtual_memory().total / 1e9:.1f} GB")
print(f"Dados: {DATA_DIR}")

# %% [markdown]
# Instrumentação: toda etapa pesada passa por `step()`, que registra tempo e memória residente (RSS).
# A tabela final de custos sai daqui.

# %%
STEP_LOG: list[dict] = []


@contextmanager
def step(name: str):
    proc = psutil.Process()
    t0 = time.perf_counter()
    yield
    dt = time.perf_counter() - t0
    rss = proc.memory_info().rss / 1e9
    STEP_LOG.append({"etapa": name, "segundos": round(dt, 1), "rss_gb": round(rss, 2)})
    print(f"[{name}] {dt:,.1f} s · RSS {rss:,.2f} GB")


# %% [markdown]
# Estilo dos gráficos: uma cor fixa por tipo de evento em todo o notebook
# (paleta categórica validada para daltonismo), grade discreta e texto em cinza.

# %%
COLORS = {"clicks": "#257de0", "carts": "#f47230", "orders": "#00b894"}
NEUTRAL = {"train": "#666666", "test": "#6a4ce2"}
INK, INK_2 = "#191919", "#666666"

plt.rcParams.update({
    "figure.dpi": 110,
    "figure.figsize": (10, 4),
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#bbbbbb",
    "axes.labelcolor": INK_2,
    "axes.titlecolor": INK,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#e6e6e6",
    "grid.linewidth": 0.8,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "lines.linewidth": 2,
    "legend.frameon": False,
    "font.size": 10,
})


def fmt_int(x: float) -> str:
    return f"{x:,.0f}".replace(",", ".")


FIG_DIR = WORK_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)
RESULTS: dict = {}   # números-chave, salvos em results.json no fim (para o README e para comparar versões)


def show(name: str):
    """Salva a figura atual em PNG (saída do notebook) e a exibe."""
    plt.savefig(FIG_DIR / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.show()


def fmt_human(v: float, _=None) -> str:
    if abs(v) >= 1e6:
        return f"{v / 1e6:.1f} M".replace(".", ",")
    if abs(v) >= 1e3:
        return f"{v / 1e3:.0f} mil"
    return f"{v:.0f}"


def fmt_pct(x: float, nd: int = 1) -> str:
    return f"{100 * x:.{nd}f}%".replace(".", ",")


# %% [markdown]
# ## 2. Ingestão: JSON Lines → Parquet com tipos mínimos
#
# O `train.jsonl` tem 11,3 GB de JSON aninhado (uma linha por sessão, com a lista de eventos).
# Ler tudo de uma vez com `pandas.read_json` estoura a memória. A estratégia:
#
# - ler o arquivo em **blocos de bytes** alinhados em `\n` (sem nunca segurar o JSON inteiro);
# - parsear cada bloco com o leitor NDJSON do polars, que é multithread, já com **schema explícito** (sem inferência);
# - "explodir" a lista de eventos e reduzir os tipos.
#
# | Coluna | Tipo | Por quê |
# |---|---|---|
# | `session` | int32 | máximo ≈ 14,6 M |
# | `aid` | int32 | máximo ≈ 1,86 M |
# | `ts` | int32 (segundos) | o original vem em ms; dividir por 1000 cabe em int32 sem perda relevante |
# | `type` | uint8 | 0 = clicks, 1 = carts, 2 = orders |
#
# São 13 bytes por evento: ~2,8 GB para os 216 M eventos de treino. O Parquet fica salvo na saída do notebook,
# para os próximos notebooks (co-visitação, ranker) anexarem sem converter de novo.

# %%
JSON_SCHEMA = {
    "session": pl.Int32,
    "events": pl.List(pl.Struct({"aid": pl.Int32, "ts": pl.Int64, "type": pl.Utf8})),
}


def iter_jsonl_blocks(path: Path, block_bytes: int = int(os.environ.get("OTTO_BLOCK_MB", 512)) * 2**20):
    """Lê um JSONL em blocos de ~block_bytes que terminam sempre numa quebra de linha."""
    tail = b""
    with open(path, "rb") as f:
        while True:
            block = f.read(block_bytes)
            if not block:
                if tail.strip():
                    yield tail
                return
            block = tail + block
            cut = block.rfind(b"\n") + 1
            if cut == 0:          # linha maior que o bloco: continua acumulando
                tail = block
                continue
            tail = block[cut:]
            yield block[:cut]


def jsonl_to_events(path: Path) -> pl.DataFrame:
    parts = []
    for raw in iter_jsonl_blocks(path):
        parts.append(
            pl.read_ndjson(io.BytesIO(raw), schema=JSON_SCHEMA)
            .explode("events")
            .unnest("events")
            .select(
                "session",
                "aid",
                (pl.col("ts") // 1000).cast(pl.Int32).alias("ts"),
                pl.col("type").replace_strict(TYPE2ID, return_dtype=pl.UInt8).alias("type"),
            )
        )
        del raw
    return pl.concat(parts, rechunk=True)


def load_events(name: str) -> pl.DataFrame:
    cache = WORK_DIR / f"otto_{name}.parquet"
    if cache.exists():
        return pl.read_parquet(cache)
    df = jsonl_to_events(DATA_DIR / f"{name}.jsonl")
    df.write_parquet(cache, compression="zstd", statistics=True)
    return df


with step("ingestão train.jsonl"):
    train = load_events("train")
with step("ingestão test.jsonl"):
    test = load_events("test")

for name, df in [("train", train), ("test", test)]:
    src = (DATA_DIR / f"{name}.jsonl").stat().st_size / 1e9
    pq = (WORK_DIR / f"otto_{name}.parquet").stat().st_size / 1e9
    print(f"{name:5s}: JSON {src:6.2f} GB → Parquet {pq:5.2f} GB · em memória {df.estimated_size() / 1e9:5.2f} GB · {fmt_int(df.height)} eventos")

train.head()

# %% [markdown]
# ### 2.1 Checagens de qualidade
#
# Antes de qualquer análise, confirmo as premissas de que o resto do notebook depende:
# sem nulos, sessões contíguas e ordenadas, eventos em ordem temporal dentro da sessão,
# e treino e teste disjuntos no tempo e nos ids de sessão.

# %%
def quality_report(df: pl.DataFrame, name: str) -> dict:
    same_session = pl.col("session").diff() == 0
    r = df.select(
        nulos=pl.sum_horizontal(pl.all().null_count()),
        sessoes_fora_de_ordem=(pl.col("session").diff() < 0).sum(),
        ts_decrescente_na_sessao=((pl.col("ts").diff() < 0) & same_session).sum(),
        tipos_invalidos=(pl.col("type") > 2).sum(),
        aid_zero=(pl.col("aid") == 0).sum(),
    ).row(0, named=True)
    return {"base": name, **r}


with step("checagens de qualidade"):
    qr = pl.DataFrame([quality_report(train, "train"), quality_report(test, "test")])
    # duplicatas exatas, numa amostra de 10% das sessões (custo de memória do hash completo não compensa)
    dup = (
        train.filter(pl.col("session") % 10 == 0)
        .select(pl.struct(pl.all()).is_duplicated().mean())
        .item()
    )
display(qr)

assert qr["nulos"].sum() == 0
assert qr["sessoes_fora_de_ordem"].sum() == 0
assert qr["ts_decrescente_na_sessao"].sum() == 0
assert qr["tipos_invalidos"].sum() == 0
assert train["session"].max() < test["session"].min(), "ids de sessão de teste deveriam vir depois dos de treino"
assert train["ts"].max() <= test["ts"].min() + 1, "o teste deveria começar depois do fim do treino"
print(f"Eventos exatamente duplicados (amostra de 10% das sessões): {fmt_pct(dup, 2)}")

# %% [markdown]
# **Leitura.** A conversão leva de 5 a 10 min, conforme a máquina que o Kaggle aloca, e reduz 11,3 GB de JSON a 1,66 GB de Parquet (2,8 GB em memória).
# Todas as premissas se confirmam: sem nulos, sessões contíguas e ordenadas, `ts` monotônico na sessão.
# Há ~0,5% de eventos repetidos exatamente (mesmo item, tipo e segundo), provavelmente cliques duplos.
# Não removo: o teste tem o mesmo ruído, e a métrica trata rótulos como conjunto.
# `aid = 0` aparece em 44 eventos do treino. No `labels.py` oficial um clique em `aid 0` seria ignorado
# (o código testa `if prev_labels[label]`, e 0 é falso em Python); aqui ele é tratado como item normal. A diferença é irrelevante nessa escala.

# %% [markdown]
# ## 3. EDA
#
# ### 3.1 Visão geral

# %%
def overview(df: pl.DataFrame, name: str) -> dict:
    r = df.select(
        sessoes=pl.col("session").n_unique(),
        itens=pl.col("aid").n_unique(),
        eventos=pl.len(),
        inicio=pl.from_epoch(pl.col("ts").min(), time_unit="s"),
        fim=pl.from_epoch(pl.col("ts").max(), time_unit="s"),
    ).row(0, named=True)
    r["dias"] = round((r["fim"] - r["inicio"]).total_seconds() / 86400, 1)
    r["eventos_por_sessao"] = round(r["eventos"] / r["sessoes"], 2)
    return {"base": name, **r}


with step("visão geral"):
    ov = pl.DataFrame([overview(train, "train"), overview(test, "test")])
display(ov)

test_aids = test.select(pl.col("aid").unique())
train_aids = train.select(pl.col("aid").unique())
cold_items = test_aids.join(train_aids, on="aid", how="anti").height
cold_events = test.join(train_aids, on="aid", how="anti").height
print(f"Itens do teste nunca vistos no treino: {fmt_int(cold_items)} ({fmt_pct(cold_items / test_aids.height, 2)} dos itens, "
      f"{fmt_pct(cold_events / test.height, 2)} dos eventos)")
del test_aids, train_aids

# %% [markdown]
# **Leitura.** 12,9 M sessões, 1,86 M itens e 217 M eventos em exatamente 4 semanas (meia-noite a meia-noite em Berlim);
# o teste é a semana seguinte, com 1,67 M sessões. **Todo item do teste aparece no treino**: não há cold start de item,
# então métodos baseados em co-ocorrência cobrem o catálogo inteiro.

# %% [markdown]
# ### 3.2 Tipos de evento e funil
#
# *Pergunta:* quão raros são carrinhos e pedidos? Isso diz quanto sinal existe para os objetivos que pesam 90% da nota.

# %%
with step("tipos e funil"):
    type_share = (
        train.group_by("type").len().sort("type")
        .with_columns(share=pl.col("len") / pl.col("len").sum())
    )
    sess = train.group_by("session").agg(
        n=pl.len(),
        has_cart=(pl.col("type") == 1).any(),
        has_order=(pl.col("type") == 2).any(),
        dur_min=(pl.col("ts").max() - pl.col("ts").min()) / 60,
    )
    funnel = {
        "clicks": 1.0,
        "carts": sess["has_cart"].mean(),
        "orders": sess["has_order"].mean(),
    }

fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
ax = axes[0]
for i, row in enumerate(type_share.iter_rows(named=True)):
    t = TYPES[row["type"]]
    ax.barh(i, row["share"], color=COLORS[t], height=0.6)
    ax.text(row["share"] + 0.01, i, f"{fmt_pct(row['share'])}  ({fmt_int(row['len'])})", va="center", color=INK)
ax.set_yticks(range(3), TYPES)
ax.invert_yaxis()
ax.set_xlim(0, 1.3)
ax.set_xticks(np.linspace(0, 1, 6))
ax.xaxis.set_major_formatter(mticker.PercentFormatter(1.0))
ax.set_title("Participação nos eventos de treino")
ax.grid(axis="y", visible=False)

ax = axes[1]
for i, t in enumerate(TYPES):
    ax.barh(i, funnel[t], color=COLORS[t], height=0.6)
    ax.text(funnel[t] + 0.01, i, fmt_pct(funnel[t]), va="center", color=INK)
ax.set_yticks(range(3), ["≥1 click", "≥1 cart", "≥1 order"])
ax.invert_yaxis()
ax.set_xlim(0, 1.15)
ax.set_xticks(np.linspace(0, 1, 6))
ax.xaxis.set_major_formatter(mticker.PercentFormatter(1.0))
ax.set_title("Sessões com pelo menos um evento do tipo")
ax.grid(axis="y", visible=False)
plt.tight_layout()
show("01_tipos_funil")

# %% [markdown]
# **Leitura.** 90% dos eventos são cliques; carts são 7,8% e orders 2,4%. Só 29,5% das sessões têm algum cart
# e 12,6% algum pedido. Os 90% da nota que vêm de carts e orders dependem de uma minoria de sessões com sinal de compra,
# por isso o denominador desses dois tipos é bem menor que o de clicks (ver seção 4).

# %% [markdown]
# ### 3.3 Tamanho e duração das sessões
#
# *Pergunta:* quanto histórico existe por sessão? Se a maioria for curta, um modelo só de histórico
# fica sem matéria-prima, e os candidatos precisam vir de fora da sessão.

# %%
with step("tamanho das sessões"):
    test_len = test.group_by("session").len()["len"].to_numpy()
    train_len = sess["n"].to_numpy()

bins = np.unique(np.logspace(0, np.log10(max(train_len.max(), test_len.max()) + 1), 45).astype(int))
fig, ax = plt.subplots(figsize=(10, 3.8))
for name, arr in [("train (sessões completas)", train_len), ("test (sessões truncadas)", test_len)]:
    h, edges = np.histogram(arr, bins=bins)
    dens = h / h.sum() / np.diff(edges)          # normaliza pela largura do bin (bins log têm larguras diferentes)
    dens = np.where(h > 0, dens, np.nan)         # bins vazios não viram uma queda vertical no eixo log
    ax.step(edges[:-1], dens, where="post", color=NEUTRAL["train" if "train" in name else "test"], label=name)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("eventos na sessão (escala log)")
ax.set_ylabel("densidade (fração por evento)")
ax.set_title("Distribuição do tamanho das sessões")
ax.legend()
show("02_tamanho_sessoes")

qs = [0.25, 0.5, 0.75, 0.9, 0.99]
qtab = pl.DataFrame({
    "quantil": [f"p{int(q * 100)}" for q in qs],
    "eventos (train)": np.quantile(train_len, qs).round(0),
    "eventos (test)": np.quantile(test_len, qs).round(0),
    "duração em dias (train)": (np.quantile(sess["dur_min"].to_numpy(), qs) / 1440).round(2),
})
display(qtab)

# %% [markdown]
# **Leitura.** A mediana do treino é de 6 eventos por sessão; no teste, por causa do truncamento, é de 2.
# Pelo menos um quarto das sessões de teste tem **um único evento** visível. A duração surpreende: a sessão mediana dura ~2 dias
# e a do p75 quase 13. "Sessão" aqui se parece mais com um **usuário anônimo ao longo do período** do que com uma visita;
# a intenção de compra se acumula em vários dias, e isso favorece sinais de frequência sobre sinais de ordem.

# %% [markdown]
# ### 3.4 Popularidade dos itens: cauda longa
#
# *Pergunta:* quão concentrada é a demanda? Isso decide se "mais populares" é um preenchimento
# razoável e quanto o catálogo pode ser podado nas matrizes de co-visitação.

# %%
with step("popularidade"):
    pop_curves = {}
    for t in TYPES:
        counts = (
            train.filter(pl.col("type") == TYPE2ID[t])
            .group_by("aid").len()
            .sort("len", descending=True)["len"].to_numpy()
        )
        cum = np.cumsum(counts) / counts.sum()
        x = np.arange(1, len(counts) + 1) / len(counts)
        idx = np.unique(np.geomspace(1, len(counts), 2000).astype(int) - 1)
        top1 = cum[max(int(0.01 * len(counts)) - 1, 0)]
        pop_curves[t] = (x[idx], cum[idx], len(counts), top1)

fig, ax = plt.subplots(figsize=(10, 4))
for t, (x, y, n, top1) in pop_curves.items():
    ax.plot(x, y, color=COLORS[t], label=f"{t}: {fmt_int(n)} itens, top 1% = {fmt_pct(top1)} dos eventos")
ax.set_xscale("log")
ax.axvline(0.01, color="#bbbbbb", lw=1, ls="--")
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{100 * v:g}%".replace(".", ",")))
ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
ax.set_xlim(1e-4, 1)
ax.set_xlabel("fração dos itens, do mais popular ao menos (escala log)")
ax.set_ylabel("fração acumulada dos eventos")
ax.set_title("Concentração da demanda por tipo de evento")
ax.legend(loc="upper left")
show("03_popularidade")

# %% [markdown]
# **Leitura.** 1% dos itens concentra 30–39% dos eventos, com cauda longa mas não extrema. Isso justifica podar o
# catálogo nas matrizes de co-visitação, e ao mesmo tempo avisa que popularidade global sozinha não personaliza
# nada: a seção 5 confirma que ela quase não acerta.

# %% [markdown]
# ### 3.5 Distribuição no tempo
#
# *Pergunta:* há sazonalidade ou mudança de regime entre treino e teste? Isso valida (ou não)
# usar a última semana do treino como validação.

# %%
with step("série temporal"):
    # agrego treino e teste separadamente: concatenar os dois copiaria ~3 GB só para um group_by
    berlin = pl.from_epoch("ts", time_unit="s").dt.replace_time_zone("UTC").dt.convert_time_zone("Europe/Berlin")
    daily = (
        pl.concat([df.group_by(berlin.dt.date().alias("dia"), "type").len() for df in (train, test)])
        .group_by("dia", "type").agg(pl.col("len").sum())
        .sort("dia", "type")
    )
    hourly = (
        train.group_by(berlin.dt.weekday().alias("dia_semana"), berlin.dt.hour().alias("hora")).len()
        .sort("dia_semana", "hora")
    )
    test_start = test.select(berlin.min().dt.date()).item()   # mesma convenção de data (Berlim) do gráfico

fig, axes = plt.subplots(3, 1, figsize=(11, 6.6), sharex=True)
for ax, t in zip(axes, TYPES):
    d = daily.filter(pl.col("type") == TYPE2ID[t])
    ax.plot(d["dia"], d["len"], color=COLORS[t], marker="o", ms=3)
    ax.axvspan(test_start, d["dia"].max(), color="#f2f2f2", zorder=0)
    ax.set_ylabel(t)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(fmt_human))
    ax.set_ylim(bottom=0)
import matplotlib.dates as mdates
axes[-1].xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.SU))
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("dom %d/%m"))   # os ticks caem sempre em domingos
axes[0].set_title("Eventos por dia (horário de Berlim); marcas nos domingos; área cinza = test.jsonl (sessões truncadas)")
plt.tight_layout()
show("04_eventos_por_dia")

grid = np.zeros((7, 24))
for r in hourly.iter_rows(named=True):
    grid[r["dia_semana"] - 1, r["hora"]] = r["len"]
fig, ax = plt.subplots(figsize=(11, 3.2))
im = ax.imshow(grid / grid.sum(), aspect="auto", cmap="Blues")
ax.set_yticks(range(7), ["seg", "ter", "qua", "qui", "sex", "sáb", "dom"])
ax.set_xticks(range(0, 24, 2))
ax.set_xlabel("hora do dia (Berlim)")
ax.grid(False)
ax.set_title("Quando as pessoas compram: fração dos eventos de treino por dia da semana e hora")
fig.colorbar(im, ax=ax, format=mticker.PercentFormatter(1.0, decimals=1), shrink=0.9)
show("05_heatmap_hora")

# %% [markdown]
# **Leitura.** O volume é estável nas quatro semanas, com picos aos **domingos** (14, 21 e 28/08) e um pico de pedidos
# na terça 09/08 (possível promoção). No horário, o pico é entre 20h e 22h, mais forte no domingo.
# Não há mudança de regime visível, o que sustenta usar a última semana do treino como validação.
# A queda no período de teste é artefato do truncamento das sessões, não queda de demanda.

# %% [markdown]
# ### 3.6 Comportamento dentro da sessão: o histórico prevê o futuro?
#
# *Pergunta:* quantos carrinhos e pedidos são de itens que a pessoa **já tinha visto** na mesma sessão?
# Se a resposta for "a maioria", o histórico da sessão é o candidato mais forte, e o baseline deve começar por ele.

# %%
with step("comportamento intra-sessão"):
    sample = train.filter(pl.col("session") % 4 == 0)  # 25% das sessões, amostra determinística
    pairs = sample.group_by("session", "aid").agg(
        first_click=pl.col("ts").filter(pl.col("type") == 0).min(),
        first_cart=pl.col("ts").filter(pl.col("type") == 1).min(),
        first_order=pl.col("ts").filter(pl.col("type") == 2).min(),
    )
    revisit = sample.select(
        pl.struct("session", "aid").is_first_distinct().not_().mean()
    ).item()
    cart_after_click = pairs.filter(pl.col("first_cart").is_not_null()).select(
        (pl.col("first_click") <= pl.col("first_cart")).fill_null(False).mean()
    ).item()
    order_after_cart = pairs.filter(pl.col("first_order").is_not_null()).select(
        (pl.col("first_cart") <= pl.col("first_order")).fill_null(False).mean()
    ).item()
    order_after_any = pairs.filter(pl.col("first_order").is_not_null()).select(
        ((pl.col("first_click") < pl.col("first_order")) | (pl.col("first_cart") < pl.col("first_order"))).fill_null(False).mean()
    ).item()
    del sample, pairs

display(Markdown(f"""
| Métrica (amostra de 25% das sessões de treino) | Valor |
|---|---|
| Eventos cujo `aid` já apareceu antes na mesma sessão | **{fmt_pct(revisit)}** |
| Itens no carrinho que foram clicados antes (ou no mesmo segundo) | **{fmt_pct(cart_after_click)}** |
| Itens pedidos que estavam no carrinho antes (ou no mesmo segundo) | **{fmt_pct(order_after_cart)}** |
| Itens pedidos com algum click ou cart estritamente antes do pedido | **{fmt_pct(order_after_any)}** |
"""))
del sess
_ = gc.collect()

# %% [markdown]
# **Leitura.** Esta é a descoberta que orienta o baseline: **91% dos itens pedidos já estavam no carrinho** e
# **80% dos itens no carrinho tinham sido clicados antes** na mesma sessão; 38% de todos os eventos revisitam um item.
# O histórico da sessão é o candidato mais forte para carts e orders.

# %% [markdown]
# ## 4. Validação local fiel ao protocolo oficial
#
# O teste do Kaggle foi gerado pelo script público dos organizadores
# ([`otto-de/recsys-dataset/src/testset.py`](https://github.com/otto-de/recsys-dataset/blob/main/src/testset.py)).
# Reproduzo a mesma lógica, vetorizada em polars, sobre a última semana do treino:
#
# 1. `split_ts = max(ts) − 7 dias`.
# 2. Sessões cujo **primeiro** evento é posterior a `split_ts` vão para a validação; as demais ficam no treino local,
#    cortadas em `ts < split_ts` e mantidas só se tiverem ≥ 2 eventos.
# 3. Na validação, removo itens que não aparecem no treino local e descarto sessões com < 2 eventos.
# 4. Para cada sessão de validação sorteio um corte `c ∈ [1, n−1]` (uniforme, semente fixa).
#    Os eventos `[0, c)` são visíveis; dos eventos `[c, n)` saem os rótulos:
#    **clicks** = primeiro clique depois do corte; **carts/orders** = conjunto de todos os carts/orders depois do corte.
#
# Única diferença conhecida: trabalho com `ts` em segundos, e o script em milissegundos.
# Eventos a menos de 1 s da fronteira de `split_ts` podem cair do outro lado; o efeito é desprezível na escala de uma semana.

# %%
def temporal_split(events: pl.DataFrame, test_days: int):
    split_ts = events["ts"].max() - test_days * 86_400
    first_ts = events.group_by("session").agg(first_ts=pl.col("ts").first())
    val_ids = first_ts.filter(pl.col("first_ts") > split_ts).select("session")

    tr = events.join(val_ids, on="session", how="anti").filter(pl.col("ts") < split_ts)
    tr = tr.filter(pl.len().over("session") >= 2)

    known = tr.select(pl.col("aid").unique())
    va = events.join(val_ids, on="session", how="semi").join(known, on="aid", how="semi")
    va = va.filter(pl.len().over("session") >= 2)
    return tr, va, split_ts


def truncate_and_label(full: pl.DataFrame, seed: int):
    lens = full.group_by("session", maintain_order=True).len()
    rng = np.random.default_rng(seed)
    cuts = lens.with_columns(cut=pl.Series(rng.integers(1, lens["len"].to_numpy())).cast(pl.Int32)).drop("len")

    # a posição é calculada antes do join: a ordem das linhas depois de um join não é garantida
    ev = full.with_columns(pos=pl.int_range(pl.len(), dtype=pl.Int32).over("session")).join(cuts, on="session")
    visible = ev.filter(pl.col("pos") < pl.col("cut")).sort("session", "pos").drop("cut", "pos")
    future = ev.filter(pl.col("pos") >= pl.col("cut"))

    lab_clicks = (
        future.filter(pl.col("type") == 0)
        .group_by("session").agg(gt=pl.col("aid").sort_by("pos").first().implode())
        .with_columns(type=pl.lit("clicks"))
    )
    lab_buys = [
        future.filter(pl.col("type") == TYPE2ID[t])
        .group_by("session").agg(gt=pl.col("aid").unique())
        .with_columns(type=pl.lit(t))
        for t in ["carts", "orders"]
    ]
    labels = pl.concat([lab_clicks, *lab_buys], how="vertical_relaxed").select("session", "type", "gt")
    return visible, labels, cuts


with step("split temporal + rótulos"):
    local_train, local_val_full, split_ts = temporal_split(train, TEST_DAYS)
    local_val, local_labels, local_cuts = truncate_and_label(local_val_full, SEED)

display(pl.DataFrame({
    "conjunto": ["treino local", "validação (sessões completas)", "validação (visível)"],
    "sessões": [local_train["session"].n_unique(), local_val_full["session"].n_unique(), local_val["session"].n_unique()],
    "eventos": [local_train.height, local_val_full.height, local_val.height],
}))
display(local_labels.group_by("type").agg(
    sessoes_com_rotulo=pl.len(), rotulos=pl.col("gt").list.len().sum(),
    denominador=pl.col("gt").list.len().clip(upper_bound=K).sum(),
).sort("type"))

# %% [markdown]
# **Leitura.** A validação tem 1,78 M sessões, na mesma ordem do teste do Kaggle (1,67 M). Os denominadores mostram o peso real
# de cada objetivo: 1,74 M rótulos de clicks contra 567 mil de carts e 310 mil de orders.

# %% [markdown]
# ### 4.1 Os rótulos batem com a implementação oficial?
#
# Transcrevo a função `ground_truth` dos organizadores em Python puro (percorre a sessão de trás para frente)
# e comparo, sessão a sessão, com a versão vetorizada, usando os mesmos cortes, em 3.000 sessões sorteadas.

# %%
def reference_labels(events: list[tuple[int, int]], cut: int) -> dict:
    """Lógica de src/labels.py + split_events do repositório oficial. events = [(aid, type), ...]."""
    nxt_click, carts, orders = None, set(), set()
    labels_at = []
    for aid, typ in reversed(events):
        labels_at.append({"clicks": nxt_click, "carts": set(carts), "orders": set(orders)})
        if typ == 0:
            nxt_click = aid
        elif typ == 1:
            carts.add(aid)
        elif typ == 2:
            orders.add(aid)
    labels_at = labels_at[::-1][:-1]           # rótulos do evento i = o que vem depois dele
    return labels_at[cut - 1]                  # o último evento visível é o de índice cut-1


rng = np.random.default_rng(0)
check_ids = rng.choice(local_cuts["session"].to_numpy(), size=min(3000, local_cuts.height), replace=False)
sub = local_val_full.filter(pl.col("session").is_in(check_ids))
cut_map = dict(local_cuts.filter(pl.col("session").is_in(check_ids)).iter_rows())
lab_map = {(s, t): set(g) for s, t, g in local_labels.filter(pl.col("session").is_in(check_ids)).iter_rows()}

mismatches = 0
for (sid,), g in sub.group_by("session", maintain_order=True):
    ref = reference_labels(list(zip(g["aid"].to_list(), g["type"].to_list())), cut_map[sid])
    for t in TYPES:
        expected = ({ref[t]} if ref[t] is not None else set()) if t == "clicks" else ref[t]
        mismatches += expected != lab_map.get((sid, t), set())
assert mismatches == 0, f"{mismatches} rótulos divergentes"
print(f"OK: rótulos idênticos à implementação de referência em {fmt_int(len(check_ids))} sessões.")

# %% [markdown]
# ### 4.2 A métrica, vetorizada, e testada contra a referência
#
# A métrica precisa rodar em segundos sobre ~1,8 M de sessões, para permitir iterar rápido.
# Implemento em polars (`list.set_intersection`) e comparo com a lógica de `evaluate.py` dos organizadores
# em dados sintéticos com casos de borda: listas com mais de 20 itens, predições repetidas, sessões sem predição.

# %%
def recall_at_k(preds: pl.DataFrame, labels: pl.DataFrame, k: int = K, truncate: bool = True) -> dict:
    """preds: session, type, pred (list) · labels: session, type, gt (list). Devolve recall por tipo e a nota.

    truncate=False só serve para o teto teórico: usa a lista inteira, mas limita os acertos a k,
    mantendo o denominador oficial min(k, |gt|).
    """
    pred = pl.col("pred").list.head(k) if truncate else pl.col("pred")
    df = labels.join(preds, on=["session", "type"], how="left").with_columns(
        hits=pred.list.set_intersection(pl.col("gt")).list.len().fill_null(0).clip(upper_bound=k),
        denom=pl.col("gt").list.len().clip(upper_bound=k),
    )
    agg = df.group_by("type").agg(pl.col("hits").sum(), pl.col("denom").sum())
    rec = dict.fromkeys(TYPES, float("nan"))
    rec.update({t: h / d for t, h, d in agg.iter_rows() if d > 0})
    rec["score"] = sum(WEIGHTS[t] * rec[t] for t in TYPES)
    return rec


def reference_recall(preds: dict, labels: dict, k: int = K) -> dict:
    """Lógica de src/evaluate.py (organizadores) em Python puro."""
    hits = dict.fromkeys(TYPES, 0)
    denom = dict.fromkeys(TYPES, 0)
    for (sid, t), gt in labels.items():
        p = preds.get((sid, t), [])
        hits[t] += len(set(p[:k]) & gt)
        denom[t] += min(k, len(gt))
    rec = {t: hits[t] / denom[t] for t in TYPES}
    rec["score"] = sum(WEIGHTS[t] * rec[t] for t in TYPES)
    return rec


rng = np.random.default_rng(1)
toy_labels, toy_preds = {}, {}
for sid in range(2000):
    for t in TYPES:
        if rng.random() < 0.3:
            continue
        n_gt = 1 if t == "clicks" else int(rng.integers(1, 30))
        toy_labels[(sid, t)] = set(rng.integers(0, 60, n_gt).tolist())
        if rng.random() < 0.9:  # 10% sem predição
            toy_preds[(sid, t)] = rng.integers(0, 60, int(rng.integers(0, 35))).tolist()

to_df = lambda d, col: pl.DataFrame(
    {"session": [s for s, _ in d], "type": [t for _, t in d], col: [list(v) for v in d.values()]},
    schema={"session": pl.Int32, "type": pl.Utf8, col: pl.List(pl.Int32)},
)
ours = recall_at_k(to_df(toy_preds, "pred"), to_df(toy_labels, "gt"))
ref = reference_recall(toy_preds, toy_labels)
assert all(abs(ours[m] - ref[m]) < 1e-12 for m in ref), (ours, ref)
print("OK: métrica vetorizada = referência:", {m: round(v, 4) for m, v in ours.items()})

# %% [markdown]
# ## 5. Baselines
#
# Todas as variantes produzem 20 itens por par sessão-tipo e são avaliadas na mesma validação local.
#
# | Variante | Ideia | Por que testar |
# |---|---|---|
# | **B0: popularidade** | os 20 itens mais frequentes de cada tipo na semana da validação | piso: o que se ganha sem personalizar nada |
# | **B1: histórico por recência** | itens da sessão, do mais recente ao mais antigo; completa com B0 | isola o valor do histórico (ver 3.6) |
# | **B2: histórico ponderado** | clicks: recência; carts/orders: soma de peso de recência × peso por tipo (click 1, cart 6, order 3); completa com B0 | trata clicks como *next-item* e carts/orders como *conjunto*, como pede a rubrica |
# | **Cobertura do histórico** | acerta todo rótulo que aparece em algum lugar do histórico visível (sem limite de 20) | teto da parte "histórico" de B1/B2: quanto ainda dá para ganhar só reordenando, e quanto exige candidatos de fora da sessão |
#
# A popularidade usa apenas os eventos **visíveis** das sessões de validação, nunca os rótulos.
# No Kaggle, o `test.jsonl` inteiro está disponível na inferência, então é o mesmo cenário.

# %%
BUY_TYPE_WEIGHTS = {0: 1.0, 1: 6.0, 2: 3.0}


def popular_items(visible: pl.DataFrame, k: int = K) -> dict[str, list[int]]:
    return {
        t: visible.filter(pl.col("type") == TYPE2ID[t]).group_by("aid").len()
        .sort(["len", "aid"], descending=[True, False]).head(k)["aid"].to_list()
        for t in TYPES
    }


def with_positions(visible: pl.DataFrame) -> pl.DataFrame:
    n = pl.len().over("session")
    pos = pl.int_range(pl.len()).over("session")
    # peso de recência de 2^0.1 − 1 ≈ 0,07 (primeiro evento) a 1 (último), como nos notebooks públicos de referência
    rec_w = (2.0 ** (0.1 + 0.9 * pos / (n - 1).clip(lower_bound=1))) - 1.0
    return visible.with_columns(pos=pos, rec_w=rec_w)


def rank_history(ev: pl.DataFrame, by: str) -> pl.DataFrame:
    """Uma lista ordenada de aids por sessão. by='recency' ou 'weighted'."""
    if by == "recency":
        score = pl.col("pos").max()
    else:
        tw = pl.col("type").replace_strict(BUY_TYPE_WEIGHTS, return_dtype=pl.Float64)
        score = (pl.col("rec_w") * tw).sum()
    return (
        ev.group_by("session", "aid").agg(score=score, last=pl.col("pos").max())
        .sort(["session", "score", "last"], descending=[False, True, True])
        .group_by("session", maintain_order=True)
        .agg(hist=pl.col("aid").head(K))
    )


def fill(hist: pl.DataFrame, pop: list[int], t: str) -> pl.DataFrame:
    pop_lit = pl.lit(pl.Series([pop], dtype=pl.List(pl.Int32))).first()
    return hist.select(
        "session",
        type=pl.lit(t),
        pred=pl.concat_list([pl.col("hist"), pop_lit]).list.unique(maintain_order=True).list.head(K),
    )


def predict(visible: pl.DataFrame, variant: str) -> pl.DataFrame:
    pop = popular_items(visible)
    sessions = visible.select(pl.col("session").unique(maintain_order=True))
    if variant == "B0":
        empty = sessions.with_columns(hist=pl.lit(pl.Series([[]], dtype=pl.List(pl.Int32))).first())
        return pl.concat([fill(empty, pop[t], t) for t in TYPES])
    ev = with_positions(visible)
    by_recency = rank_history(ev, "recency")
    if variant == "B1":
        return pl.concat([fill(by_recency, pop[t], t) for t in TYPES])
    if variant == "B2":
        weighted = rank_history(ev, "weighted")
        return pl.concat([fill(by_recency, pop["clicks"], "clicks"),
                          fill(weighted, pop["carts"], "carts"),
                          fill(weighted, pop["orders"], "orders")])
    raise ValueError(variant)


def history_ceiling(visible: pl.DataFrame) -> pl.DataFrame:
    """Predição 'oráculo': o histórico inteiro, sem corte em 20. Mede cobertura, não é uma submissão válida."""
    hist = visible.group_by("session").agg(pred=pl.col("aid").unique())
    return pl.concat([hist.with_columns(type=pl.lit(t)) for t in TYPES]).select("session", "type", "pred")


results = []
for variant, label in [("B0", "B0 · popularidade"), ("B1", "B1 · histórico por recência"), ("B2", "B2 · histórico ponderado")]:
    with step(f"baseline {variant}"):
        preds = predict(local_val, variant)
        assert preds.group_by("session", "type").len()["len"].max() == 1
        assert preds["pred"].list.len().max() <= K
        results.append({"variante": label, **recall_at_k(preds, local_labels)})
        if variant == "B2":
            preds_b2 = preds
with step("teto do histórico"):
    results.append({"variante": "Cobertura do histórico (teto de B1/B2 sem o preenchimento)",
                    **recall_at_k(history_ceiling(local_val), local_labels, truncate=False)})

res = pl.DataFrame(results).rename({"score": "nota ponderada"})
display(res.with_columns(pl.exclude("variante").round(4)))

# %% [markdown]
# **Leitura.**
#
# - **Popularidade sozinha não serve (0,011).** Com 1,86 M de itens, uma lista global de 20 quase nunca acerta.
# - **O histórico explica quase tudo (B1 = 0,472).** Era o esperado depois da seção 3.6.
# - **Ponderar por tipo ajuda onde a rubrica pesa mais.** O B2 ganha +1,7 ponto em orders e +0,1 em carts.
#   Clicks não muda, pois usa a mesma ordem por recência. A nota passa a **0,4829**.
# - **O B2 já encosta no teto do histórico.** A cobertura (todo rótulo presente em qualquer ponto do histórico visível)
#   dá 0,4842, apenas 0,13 ponto acima. Reordenar o histórico não rende mais nada.
#   O próximo ganho só pode vir de **candidatos de fora da sessão**.

# %% [markdown]
# ### 5.1 Contribuição de cada tipo para a nota
#
# A nota é aditiva: `0.1·R_clicks + 0.3·R_carts + 0.6·R_orders`. Decompor mostra de onde vem cada ganho.

# %%
fig, ax = plt.subplots(figsize=(10, 3.6))
names = res["variante"].to_list()
left = np.zeros(len(names))
for t in TYPES:
    contrib = (res[t] * WEIGHTS[t]).to_numpy()
    ax.barh(names, contrib, left=left, color=COLORS[t], height=0.6, label=f"{t} (peso {WEIGHTS[t]:.0%})",
            edgecolor="white", linewidth=2)
    left += contrib
for i, total in enumerate(left):
    ax.text(total + 0.005, i, f"{total:.4f}", va="center", color=INK)
ax.invert_yaxis()
ax.set_xlim(0, left.max() * 1.15)
ax.set_xlabel("contribuição para a nota ponderada")
ax.set_title("Recall@20 ponderado na validação local, decomposto por tipo")
ax.legend(ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.22))
ax.grid(axis="y", visible=False)
show("06_baselines")

# %% [markdown]
# ### 5.2 Onde o B2 erra: recall por tamanho do histórico visível
#
# Se o recall cai para sessões curtas, o próximo passo é gerar candidatos **fora** da sessão
# (co-visitação), justamente onde o histórico acaba.

# %%
buckets = [(1, 1, "1"), (2, 3, "2–3"), (4, 7, "4–7"), (8, 15, "8–15"), (16, 10**9, "16+")]
vis_len = local_val.group_by("session").agg(n=pl.len())
bucket_expr = pl.when(pl.col("n") <= 1).then(pl.lit("1"))
for lo, hi, name in buckets[1:]:
    bucket_expr = bucket_expr.when(pl.col("n").is_between(lo, hi)).then(pl.lit(name))
vis_len = vis_len.with_columns(bucket=bucket_expr)

by_bucket = []
for _, _, name in buckets:
    ids = vis_len.filter(pl.col("bucket") == name).select("session")
    lab = local_labels.join(ids, on="session", how="semi")
    r = recall_at_k(preds_b2.join(ids, on="session", how="semi"), lab)
    by_bucket.append({"histórico visível": name, "sessões": ids.height, **r})
by_bucket = pl.DataFrame(by_bucket)

fig, ax = plt.subplots(figsize=(10, 3.8))
xs = np.arange(len(buckets))
for t in TYPES:
    ys = by_bucket[t].to_numpy()
    ax.plot(xs, ys, color=COLORS[t], marker="o", ms=7, label=t)
ax.set_xticks(xs, [f"{b}\n({fmt_int(n)} sessões)" for b, n in zip(by_bucket["histórico visível"], by_bucket["sessões"])])
ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
ax.set_ylim(0, 1)
ax.set_xlabel("eventos visíveis na sessão de validação")
ax.set_ylabel("Recall@20")
ax.set_title("B2: recall por tamanho do histórico")
ax.legend(ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.3))
show("07_recall_por_tamanho")
display(by_bucket.with_columns(pl.col(TYPES + ["score"]).round(4)))

# %% [markdown]
# **Leitura.** Sessões com um único evento visível são 45% da validação e têm a pior nota (0,35). É ali que o histórico
# simplesmente não existe. O recall de **carts cai** com o tamanho do histórico (de 36% para 25%), enquanto o de orders sobe:
# sessões longas colocam no carrinho muitos itens novos que o histórico não contém. As duas falhas apontam para o mesmo remédio,
# um gerador de candidatos baseado em co-ocorrência entre itens.

# %% [markdown]
# ## 6. Submissão do B2 sobre o test.jsonl real
#
# Mesmo código, agora com o `test.jsonl` oficial. O arquivo fica na saída do notebook;
# a competição encerrou, mas o Kaggle ainda aceita *late submissions* para obter a nota pública e privada.

# %%
with step("submissão B2"):
    sub_preds = predict(test, "B2")
    submission = sub_preds.select(
        session_type=pl.format("{}_{}", "session", "type"),
        labels=pl.col("pred").cast(pl.List(pl.Utf8)).list.join(" "),
    )
    submission.write_csv(WORK_DIR / "submission.csv")

expected_rows = test["session"].n_unique() * 3
assert submission.height == expected_rows, (submission.height, expected_rows)
print(f"submission.csv: {fmt_int(submission.height)} linhas (= 3 × {fmt_int(expected_rows // 3)} sessões)")
submission.head(6)

# %% [markdown]
# ## 7. Custo computacional

# %%
display(pl.DataFrame(STEP_LOG))
print(f"Tempo total medido: {sum(s['segundos'] for s in STEP_LOG) / 60:,.1f} min · "
      f"pico de RSS observado: {max(s['rss_gb'] for s in STEP_LOG):,.1f} GB")

# %%
import json

RESULTS.update({
    "versoes": {"python": platform.python_version(), "polars": pl.__version__, "numpy": np.__version__},
    "maquina": {"cpus": os.cpu_count(), "ram_gb": round(psutil.virtual_memory().total / 1e9, 1)},
    "qualidade": qr.to_dicts(),
    "duplicatas_amostra_10pct": dup,
    "visao_geral": [{k: str(v) for k, v in r.items()} for r in ov.to_dicts()],
    "itens_frios_teste": {"itens": cold_items, "eventos": cold_events},
    "participacao_tipos": {TYPES[r["type"]]: r["share"] for r in type_share.to_dicts()},
    "funil_sessoes": funnel,
    "quantis_sessao": qtab.to_dicts(),
    "top1pct_itens_share": {t: v[3] for t, v in pop_curves.items()},
    "comportamento": {"revisita": revisit, "cart_apos_click": cart_after_click,
                      "order_apos_cart": order_after_cart, "order_apos_qualquer": order_after_any},
    "split": {"split_ts": int(split_ts),
              "sessoes_treino_local": local_train["session"].n_unique(),
              "sessoes_validacao": local_val["session"].n_unique()},
    "rotulos": local_labels.group_by("type").agg(n=pl.len(), denom=pl.col("gt").list.len().clip(upper_bound=K).sum()).to_dicts(),
    "baselines": res.to_dicts(),
    "b2_por_tamanho": by_bucket.to_dicts(),
    "custo": STEP_LOG,
})
(WORK_DIR / "results.json").write_text(json.dumps(RESULTS, indent=2, ensure_ascii=False, default=str))
print("results.json e figures/*.png salvos em", WORK_DIR)

# %% [markdown]
# ## 8. Conclusões e próximos passos
#
# **O que este notebook estabelece**
#
# | | |
# |---|---|
# | Pipeline de dados | JSON 11,3 GB → Parquet 1,66 GB em 5–10 min, 2,8 GB em memória; reaproveitável como saída do notebook |
# | Validação | split temporal e rótulos idênticos ao protocolo oficial, verificados contra uma reimplementação de referência |
# | Métrica | Recall@20 ponderado vetorizado (segundos para 1,8 M de sessões), verificado contra a lógica de `evaluate.py` |
# | Baseline | **B2 = 0,4829** na validação local (clicks 0,326 · carts 0,312 · orders 0,594) |
# | Custo | 10–15 min de CPU (4 núcleos, varia com a máquina), pico de ~21 GB de RAM |
#
# **O que os dados dizem**
#
# 1. A nota é decidida por carts e orders, e a intenção de compra é muito repetitiva: 91% dos pedidos já estavam no carrinho.
# 2. Por isso um baseline só de histórico já chega a 0,48, e ponderar por tipo ajuda justamente em orders, o tipo de peso 0,6.
# 3. O histórico está esgotado: o B2 fica a 0,13 ponto da cobertura máxima do histórico.
# 4. As falhas estão nas sessões de 1 evento (45% da validação) e nos carts de sessões longas. Nos dois casos, o item certo não está no histórico.
#
# **Próximos passos**
#
# - **V1: matrizes de co-visitação** (click→click ponderada por tempo, cart/order→cart/order ponderada por tipo, buy→buy),
#   completando o histórico com os vizinhos dos itens da sessão em vez de popularidade global. É o remédio direto para o achado 4.
# - Medir o **recall dos candidatos** (ex.: @50, @100) separadamente da ordenação, já pensando no ranker da V2.
# - Opcional: enviar o `submission.csv` como *late submission* para ter a nota oficial e checar a correlação com a validação local.

