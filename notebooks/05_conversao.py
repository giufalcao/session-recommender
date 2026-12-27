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
# # OTTO V2.1: features de conversão no ranker
#
# **Série OTTO, notebook 5 de 5** · anterior: [04 · V2 ranker](04_ranker.py) · próximo: ainda não há
#
# > **Versão corrigida (23/12/2026).** Nas versões anteriores, um bug no filtro das últimas 30 ações deixava fora das matrizes toda
# > sessão com menos de 30 eventos. Este run usa as matrizes novas.
#
# **Ponto de partida** ([notebook 04](04_ranker.py)): o ranker V2 é avaliado
# na metade da validação que ele não viu no treino. Carts e orders somam 90% do peso da nota, então o alvo é **compras**.
#
# **Hipótese:** o V2 sabe *quando* um item foi visto, mas não sabe se aquele item *costuma ser comprado*. Dois itens vistos
# há um minuto recebem quase as mesmas features, mesmo que um vire compra 10 vezes mais que o outro.
#
# **O que testo**, dois grupos de features:
#
# | Grupo | Pergunta que responde | De onde vem |
# |---|---|---|
# | A · conversão do item | este item costuma ir para o carrinho? e do carrinho para o pedido? está em alta? | só semanas **anteriores** à validação |
# | B · sessão × item | a pessoa voltou ao item em outra visita? quanto tempo ficou nele? foi ao carrinho há quanto tempo? | parte visível da sessão |
#
# **Regra de decisão, escrita antes de rodar.** A comparação principal é uma só: V2.1 (V2 + A + B) contra V2. Adoto a V2.1 se:
#
# 1. o intervalo de 95% do ganho (bootstrap pareado por sessão) ficar todo acima de zero; **e**
# 2. o ganho em carts e orders for positivo nas três sementes de treino. O bootstrap só mede o acaso das sessões; treinar de
#    novo com outra semente também muda a nota, e um ganho menor que essa variação não vale nada.
#
# Os grupos A e B sozinhos servem para entender de onde vem o ganho, não para decidir.
#
# **Escopo:** só validação local, sem submissão.

# %% [markdown]
# ## 1. Setup

# %%
import gc
import io
import json
import os
import platform
import resource
import time
from contextlib import contextmanager
from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import polars as pl
import psutil
from IPython.display import display

WORK_DIR = Path(os.environ.get("OTTO_WORK_DIR", "/kaggle/working"))
INPUT_DIR = Path(os.environ.get("OTTO_INPUT_DIR", "/kaggle/input"))
WORK_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR = WORK_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)

SEED = 42
TEST_DAYS = 7
K = 20
WEIGHTS = {"clicks": 0.10, "carts": 0.30, "orders": 0.60}
TYPES = ["clicks", "carts", "orders"]
TYPE2ID = {t: i for i, t in enumerate(TYPES)}
TYPE_WEIGHT = {0: 1.0, 1: 6.0, 2: 3.0}
HOUR = 3600

V1_TOPK = {"carts_orders": 15, "buy2buy": 15, "clicks_decay": 20, "buy_forward": 20}   # regras V1.1
N_HIST, N_NB = 40, 40              # candidatos: até 40 do histórico + 40 vizinhos de clicks + 40 de compra
N_CHUNKS = int(os.environ.get("OTTO_N_CHUNKS", 8))
TRAIN_CLICK_SESS = int(os.environ.get("OTTO_TRAIN_CLICK_SESS", 150_000))   # sessões sorteadas para o modelo de clicks
MAX_TRAIN_SESS = int(os.environ.get("OTTO_MAX_TRAIN_SESS", 200_000))       # teto de sessões por modelo
SEEDS = [42, 43, 44]               # sementes de treino para carts e orders
N_BOOT = int(os.environ.get("OTTO_N_BOOT", 200))
LGB_PARAMS = dict(
    objective="lambdarank", metric="ndcg", n_estimators=int(os.environ.get("OTTO_N_TREES", 400)),
    learning_rate=0.05, num_leaves=63, min_child_samples=50, subsample=0.8, subsample_freq=1,
    colsample_bytree=0.8, n_jobs=os.cpu_count(), random_state=SEED, verbose=-1,
)

pl.Config.set_tbl_rows(30)
pl.Config.set_thousands_separator(".")
pl.Config.set_decimal_separator(",")
print(f"Python {platform.python_version()} · polars {pl.__version__} · lightgbm {lgb.__version__}")
print(f"CPUs: {os.cpu_count()} · RAM total: {psutil.virtual_memory().total / 1e9:.1f} GB")

# %%
STEP_LOG: list[dict] = []
RESULTS: dict = {}


@contextmanager
def step(name: str):
    proc = psutil.Process()
    t0 = time.perf_counter()
    yield
    dt = time.perf_counter() - t0
    rss = proc.memory_info().rss / 1e9
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1024 if platform.system() == "Linux" else 1) / 1e9
    STEP_LOG.append({"etapa": name, "segundos": round(dt, 1), "rss_gb": round(rss, 2), "pico_gb": round(peak, 2)})
    print(f"[{name}] {dt:,.1f} s · RSS {rss:,.2f} GB · pico até aqui {peak:,.2f} GB")


COLORS = {"clicks": "#257de0", "carts": "#f47230", "orders": "#00b894"}
VARIANT_COLORS = {"B2": "#9a9a9a", "V1": "#191919"}
INK, INK_2 = "#191919", "#666666"
plt.rcParams.update({
    "figure.dpi": 110, "figure.figsize": (10, 4),
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bbbbbb",
    "axes.labelcolor": INK_2, "axes.titlecolor": INK, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.grid": True, "axes.axisbelow": True,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "xtick.color": INK_2, "ytick.color": INK_2,
    "lines.linewidth": 2, "legend.frameon": False, "font.size": 10,
})


def show(name: str):
    plt.savefig(FIG_DIR / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.show()


def fmt_int(x: float) -> str:
    return f"{x:,.0f}".replace(",", ".")


def br(x: float, n: int = 4, sinal: bool = False) -> str:
    return f"{x:{'+' if sinal else ''}.{n}f}".replace(".", ",")


# %% [markdown]
# ## 2. Dados, validação e matrizes
#
# Dados, split e métrica são cópias exatas dos notebooks anteriores. As matrizes de 40 vizinhos vêm prontas do
# notebook 03, anexado como fonte: o split é determinístico, então elas correspondem a esta mesma validação. A conferência
# está na seção 3: as regras V1.1 têm de repetir a nota do notebook 03.

# %%
JSON_SCHEMA = {
    "session": pl.Int32,
    "events": pl.List(pl.Struct({"aid": pl.Int32, "ts": pl.Int64, "type": pl.Utf8})),
}


def iter_jsonl_blocks(path: Path, block_bytes: int = 512 * 2**20):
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
            if cut == 0:
                tail = block
                continue
            tail = block[cut:]
            yield block[:cut]


def jsonl_to_events(path: Path) -> pl.DataFrame:
    parts = [
        pl.read_ndjson(io.BytesIO(raw), schema=JSON_SCHEMA)
        .explode("events").unnest("events")
        .select("session", "aid", (pl.col("ts") // 1000).cast(pl.Int32).alias("ts"),
                pl.col("type").replace_strict(TYPE2ID, return_dtype=pl.UInt8).alias("type"))
        for raw in iter_jsonl_blocks(path)
    ]
    return pl.concat(parts, rechunk=True)


def load_events(name: str) -> pl.DataFrame:
    hits = sorted(INPUT_DIR.rglob(f"otto_{name}.parquet"))
    if hits:
        print(f"{name}: Parquet do notebook 01 em {hits[0]}")
        return pl.read_parquet(hits[0])
    src = sorted(INPUT_DIR.rglob(f"{name}.jsonl"))
    assert src, f"nem otto_{name}.parquet nem {name}.jsonl encontrados em {INPUT_DIR}"
    print(f"{name}: convertendo {src[0]}")
    return jsonl_to_events(src[0])


def previous(name: str) -> dict:
    hits = sorted(INPUT_DIR.rglob(name))
    assert hits, f"{name} não encontrado: anexe o notebook anterior como fonte"
    return json.loads(hits[0].read_text())


PREV3 = previous("results_v11.json")
assert set(PREV3["adotadas"]) == {"A3", "A4"}, f"a V1.1 deste notebook é A3 + A4, mas o 03 adotou {PREV3['adotadas']}"
REF_V11 = {r["variante"]: r["nota"] for r in PREV3["resultados"]}["V1.1"]
REF_HALF = {r["modelo"]: r["score"] for r in previous("results_v2.json")["mesma_metade"]}


with step("carregar dados"):
    train = load_events("train")
    test = load_events("test")
print(f"train: {fmt_int(train.height)} eventos · test: {fmt_int(test.height)} eventos")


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
    ev = full.with_columns(pos=pl.int_range(pl.len(), dtype=pl.Int32).over("session")).join(cuts, on="session")
    visible = ev.filter(pl.col("pos") < pl.col("cut")).sort("session", "pos").drop("cut", "pos")
    future = ev.filter(pl.col("pos") >= pl.col("cut"))
    lab_clicks = (
        future.filter(pl.col("type") == 0)
        .group_by("session").agg(gt=pl.col("aid").sort_by("pos").first().implode())
        .with_columns(type=pl.lit("clicks"))
    )
    lab_buys = [
        future.filter(pl.col("type") == TYPE2ID[t]).group_by("session").agg(gt=pl.col("aid").unique())
        .with_columns(type=pl.lit(t))
        for t in ["carts", "orders"]
    ]
    labels = pl.concat([lab_clicks, *lab_buys], how="vertical_relaxed").select("session", "type", "gt")
    return visible, labels, cuts


def recall_at_k(preds: pl.DataFrame, labels: pl.DataFrame, k: int = K, truncate: bool = True) -> dict:
    pred = pl.col("pred").list.head(k) if truncate else pl.col("pred")
    df = labels.join(preds, on=["session", "type"], how="left").with_columns(
        hits=pred.list.set_intersection(pl.col("gt")).list.len().fill_null(0).clip(upper_bound=K),
        denom=pl.col("gt").list.len().clip(upper_bound=K),
    )
    agg = df.group_by("type").agg(pl.col("hits").sum(), pl.col("denom").sum())
    rec = dict.fromkeys(TYPES, float("nan"))
    rec.update({t: h / d for t, h, d in agg.iter_rows() if d > 0})
    rec["score"] = sum(WEIGHTS[t] * rec[t] for t in TYPES)
    return rec




with step("split temporal + rótulos"):
    local_train, local_val_full, split_ts = temporal_split(train, TEST_DAYS)
    local_val, local_labels, _ = truncate_and_label(local_val_full, SEED)
    del local_val_full, train, test
    gc.collect()
print(f"validação: {fmt_int(local_val['session'].n_unique())} sessões")
REAL_DATA = local_val["session"].n_unique() > 1_000_000

# %% [markdown]
# ### 2.1 Conversão por item, só com o passado
#
# A unidade é a **sessão**: de cada 100 sessões que tocaram o item, quantas o puseram no carrinho e quantas o compraram.
# Contar eventos inflaria itens que alguém clicou dez vezes.
#
# Um item com 1 sessão e 1 compra não converte 100%. Por isso cada taxa é puxada para a média geral, como se o item já
# tivesse `M` sessões com a taxa média: com poucas sessões vale a média; com muitas, vale o próprio item.

# %%
M = 20.0


def item_conversion(events: pl.DataFrame, end_ts: int, n_chunks: int = 8) -> tuple[pl.DataFrame, dict]:
    parts = []
    for c in range(n_chunks):                 # por blocos de sessões: o par sessão × item não cabe folgado na memória
        pair = events.filter(pl.col("session") % n_chunks == c).group_by("session", "aid").agg(
            clicks=(pl.col("type") == 0).sum(), cart=(pl.col("type") == 1).any(), order=(pl.col("type") == 2).any(),
            recent=(pl.col("ts") >= end_ts - 7 * 86_400).any(),
        )
        parts.append(pair.group_by("aid").agg(
            n=pl.len().cast(pl.Int64), cart=pl.col("cart").sum().cast(pl.Int64), order=pl.col("order").sum().cast(pl.Int64),
            both=(pl.col("cart") & pl.col("order")).sum().cast(pl.Int64), again=(pl.col("clicks") >= 2).sum().cast(pl.Int64),
            recent=pl.col("recent").sum().cast(pl.Int64),
        ))
        del pair
        gc.collect()
    it = pl.concat(parts).group_by("aid").agg(pl.all().sum())
    tot = it.select(pl.exclude("aid").sum()).row(0, named=True)
    prior = {"cv_cart": tot["cart"] / tot["n"], "cv_order": tot["order"] / tot["n"], "cv_cart_order": tot["both"] / tot["cart"],
             "cv_again": tot["again"] / tot["n"], "trend7": tot["recent"] / tot["n"]}
    rate = lambda num, den, p: (pl.col(num) + M * prior[p]) / (pl.col(den) + M)
    out = it.select("aid", past_sess=pl.col("n"), cv_cart=rate("cart", "n", "cv_cart"), cv_order=rate("order", "n", "cv_order"),
                    cv_cart_order=rate("both", "cart", "cv_cart_order"), cv_again=rate("again", "n", "cv_again"),
                    trend7=rate("recent", "n", "trend7")).with_columns(pl.exclude("aid").cast(pl.Float32))
    return out, prior


with step("conversão por item"):
    assert local_train["ts"].max() < split_ts <= local_val["ts"].min(), "a conversão não pode ver a semana de validação"
    ITEM_CV, CV_PRIOR = item_conversion(local_train, split_ts)

# conferência contra um cálculo direto em Python, em itens sorteados
probe = ITEM_CV.filter(pl.col("past_sess").is_between(5, 500)).sort("aid").sample(n=20, seed=SEED)["aid"].to_list()
by_pair: dict = {}
for sess_, aid_, ts_, ty_ in local_train.filter(pl.col("aid").is_in(probe)).select("session", "aid", "ts", "type").iter_rows():
    by_pair.setdefault(aid_, {}).setdefault(sess_, set()).add(ty_)
for a, cv_c, cv_o, cv_co in ITEM_CV.filter(pl.col("aid").is_in(probe)).select("aid", "cv_cart", "cv_order", "cv_cart_order").iter_rows():
    ss = list(by_pair[a].values())
    n_c, n_o, n_b = sum(1 in x for x in ss), sum(2 in x for x in ss), sum({1, 2} <= x for x in ss)
    want = [(n_c + M * CV_PRIOR["cv_cart"]) / (len(ss) + M), (n_o + M * CV_PRIOR["cv_order"]) / (len(ss) + M),
            (n_b + M * CV_PRIOR["cv_cart_order"]) / (n_c + M)]
    assert np.allclose([cv_c, cv_o, cv_co], want, rtol=1e-4), (a, want)
del local_train, by_pair
gc.collect()
print(f"{fmt_int(ITEM_CV.height)} itens · conferido em {len(probe)} itens")
print("taxas gerais:", {k: round(v, 4) for k, v in CV_PRIOR.items()})
display(ITEM_CV.filter(pl.col("past_sess") >= 100).select(
    pl.col("cv_cart", "cv_order", "cv_cart_order").quantile(0.1).name.suffix(" p10"),
    pl.col("cv_cart", "cv_order", "cv_cart_order").quantile(0.9).name.suffix(" p90")).with_columns(pl.all().round(4)))

# %%
def load_matrix(name: str, topk: int = 40) -> pl.DataFrame:
    hits = sorted(INPUT_DIR.rglob(f"covisit_{name}.parquet"))
    assert hits, f"covisit_{name}.parquet não encontrado: anexe o notebook 03 como fonte"
    return pl.read_parquet(hits[0]).filter(pl.col("rank") < topk)


with step("carregar matrizes"):
    MATS40 = {n: load_matrix(n) for n in V1_TOPK}
for n, m in MATS40.items():
    print(f"  {n}: {fmt_int(m.height)} linhas")

# %% [markdown]
# ## 3. Regras V1.1 (referência)
#
# Mesmo código do notebook 03. A V1.1 usa `clicks_decay` no lugar de `clicks` e a matriz `buy_forward` como votos extras.

# %%
def history_frames(visible: pl.DataFrame) -> pl.DataFrame:
    """Por sessão: lista por recência, número de itens únicos e scores ponderados (cauda longa)."""
    n = pl.len().over("session")
    pos = pl.int_range(pl.len()).over("session")
    frac = pos / (n - 1).clip(lower_bound=1)
    tw = pl.col("type").replace_strict(TYPE_WEIGHT, return_dtype=pl.Float64)
    ev = visible.with_columns(
        pos=pos,
        w_click=((2.0 ** (0.1 + 0.9 * frac)) - 1.0) * tw,     # logspace(0.1, 1) da referência
        w_buy=((2.0 ** (0.5 + 0.5 * frac)) - 1.0) * tw,       # logspace(0.5, 1) da referência
    )
    per_aid = ev.group_by("session", "aid").agg(
        last=pl.col("pos").max(), w_click=pl.col("w_click").sum(), w_buy=pl.col("w_buy").sum(),
        is_buy=(pl.col("type") > 0).any(),
    )
    return per_aid


def ranked_list(df: pl.DataFrame, score: str | list[str], name: str, k: int | None = None) -> pl.DataFrame:
    scores = [score] if isinstance(score, str) else score
    agg = pl.col("aid").head(k) if k else pl.col("aid")
    return (
        df.sort(["session", *scores, "aid"], descending=[False, *[True] * len(scores), False])
        .group_by("session", maintain_order=True).agg(agg.alias(name))
    )


def neighbor_counts(src: pl.DataFrame, mat: pl.DataFrame) -> pl.DataFrame:
    """src: session, aid  →  session, aid (vizinho), cnt, wsum."""
    return (
        src.join(mat.select("aid_x", "aid_y", "w"), left_on="aid", right_on="aid_x")
        .group_by("session", "aid_y").agg(cnt=pl.len(), wsum=pl.col("w").sum())
        .rename({"aid_y": "aid"})
    )


def popular(visible: pl.DataFrame, type_id: int, k: int = 100) -> list[int]:
    return (visible.filter(pl.col("type") == type_id).group_by("aid").len()
            .sort(["len", "aid"], descending=[True, False]).head(k)["aid"].to_list())



def candidate_pools(visible: pl.DataFrame, mats: dict) -> pl.DataFrame:
    per_aid = history_frames(visible)
    hist_src = per_aid.select("session", "aid")
    buy_src = per_aid.filter(pl.col("is_buy")).select("session", "aid")

    nb_click = neighbor_counts(hist_src, mats["clicks"]).join(hist_src, on=["session", "aid"], how="anti")
    buy_votes = [neighbor_counts(hist_src, mats["carts_orders"]), neighbor_counts(buy_src, mats["buy2buy"])]
    if "buy_forward" in mats:
        buy_votes.append(neighbor_counts(hist_src, mats["buy_forward"]))
    nb_buy = (
        pl.concat(buy_votes)
        .group_by("session", "aid").agg(pl.col("cnt").sum(), pl.col("wsum").sum())
        .join(hist_src, on=["session", "aid"], how="anti")
    )

    b2b_bonus = neighbor_counts(buy_src, mats["buy2buy"]).select("session", "aid", bonus=pl.col("cnt") * 0.1)
    long_buy = (
        pl.concat([per_aid.select("session", "aid", s=pl.col("w_buy")),
                   b2b_bonus.select("session", "aid", s=pl.col("bonus"))])
        .group_by("session", "aid").agg(pl.col("s").sum())
    )

    return (
        per_aid.group_by("session").agg(n_unique=pl.len())
        .join(ranked_list(per_aid, "last", "hist"), on="session")
        .join(ranked_list(per_aid, "w_click", "hist_w_click", K), on="session")
        .join(ranked_list(long_buy, "s", "hist_w_buy", K), on="session")
        .join(ranked_list(nb_click, ["cnt", "wsum"], "nb_click", 100), on="session", how="left")
        .join(ranked_list(nb_buy, ["cnt", "wsum"], "nb_buy", 100), on="session", how="left")
        .with_columns(pl.col("nb_click", "nb_buy").fill_null(pl.lit([], dtype=pl.List(pl.Int32))))
    )


def candidate_pools_chunked(visible: pl.DataFrame, mats: dict, n_chunks: int = 8) -> pl.DataFrame:
    out = []
    for c in range(n_chunks):
        out.append(candidate_pools(visible.filter(pl.col("session") % n_chunks == c), mats))
        gc.collect()
    return pl.concat(out)


def lit_list(values: list[int]) -> pl.Expr:
    return pl.lit(pl.Series([values], dtype=pl.List(pl.Int32))).first()


def apply_rules(pools: pl.DataFrame, pop_clicks: list[int], pop_orders: list[int]) -> pl.DataFrame:
    long = pl.col("n_unique") >= K
    clicks = pl.when(long).then(pl.col("hist_w_click")).otherwise(
        pl.concat_list("hist", "nb_click", lit_list(pop_clicks)).list.unique(maintain_order=True)
    ).list.head(K)
    buys = pl.when(long).then(pl.col("hist_w_buy")).otherwise(
        pl.concat_list("hist", "nb_buy", lit_list(pop_orders)).list.unique(maintain_order=True)
    ).list.head(K)
    wide = pools.select("session", clicks=clicks, carts=buys, orders=buys)
    return wide.unpivot(index="session", variable_name="type", value_name="pred")




def as_rule_mats(mats: dict, topk: dict) -> dict:
    out = {"carts_orders": mats["carts_orders"], "buy2buy": mats["buy2buy"], "clicks": mats["clicks_decay"],
           "buy_forward": mats["buy_forward"]}
    keys = {"carts_orders": "carts_orders", "buy2buy": "buy2buy", "clicks": "clicks_decay", "buy_forward": "buy_forward"}
    return {k: v.filter(pl.col("rank") < topk[keys[k]]) for k, v in out.items()}


pop_clicks_val = popular(local_val, 0)
pop_orders_val = popular(local_val, 2)
with step("regras V1.1"):
    rule_mats = as_rule_mats(MATS40, V1_TOPK)
    preds_rules = apply_rules(candidate_pools_chunked(local_val, rule_mats), pop_clicks_val, pop_orders_val)
    rec_rules_full = recall_at_k(preds_rules, local_labels)
    del rule_mats
print({k: round(v, 4) for k, v in rec_rules_full.items()})
if REAL_DATA:
    assert abs(rec_rules_full["score"] - REF_V11) < 5e-4, (rec_rules_full, REF_V11)

# %% [markdown]
# ## 4. Metades de treino e de avaliação
#
# A divisão é por sessão (`hash` da sessão), então nenhuma sessão aparece nas duas metades. Para o treino, uso as sessões
# com rótulo de cart ou order (todas) e uma amostra das demais para o modelo de clicks.

# %%
val_sessions = local_val.select(pl.col("session").unique())
half = val_sessions.with_columns(is_eval=(pl.col("session").hash(SEED) % 2 == 0))
eval_ids = half.filter(pl.col("is_eval")).select("session")
train_ids_all = half.filter(~pl.col("is_eval")).select("session")

buy_label_ids = (local_labels.filter(pl.col("type") != "clicks").select("session").unique()
                 .join(train_ids_all, on="session", how="semi"))
other_ids = train_ids_all.join(buy_label_ids, on="session", how="anti")
other_ids = other_ids.sample(n=min(TRAIN_CLICK_SESS, other_ids.height), seed=SEED)
train_ids = pl.concat([buy_label_ids, other_ids])
print(f"avaliação: {fmt_int(eval_ids.height)} sessões · treino: {fmt_int(train_ids.height)} sessões "
      f"({fmt_int(buy_label_ids.height)} com rótulo de compra + {fmt_int(other_ids.height)} sorteadas)")

# %% [markdown]
# ## 5. Candidatos e features
#
# Os candidatos e as 30 features do V2 são cópia exata do notebook 04. As 14 novas entram ao lado delas.
#
# **Visita:** um intervalo de mais de 30 min sem eventos abre uma visita nova dentro da mesma sessão (as sessões do OTTO
# duram dias).

# %%
def rule_ranks(preds: pl.DataFrame) -> dict:
    return {
        name: preds.filter(pl.col("type") == t).select("session", pl.col("pred").alias("aid")).explode("aid")
        .with_columns(pl.int_range(pl.len(), dtype=pl.Int16).over("session").alias(name))
        for name, t in [("rule_rank_click", "clicks"), ("rule_rank_buy", "orders")]
    }


RULE_RANK = rule_ranks(preds_rules)
ITEM_POP = local_val.group_by("aid").agg(
    pop_click=(pl.col("type") == 0).sum(), pop_cart=(pl.col("type") == 1).sum(), pop_order=(pl.col("type") == 2).sum()
)
FEATS = [
    "in_hist", "pos_from_end", "secs_since", "n_click", "n_cart", "n_order", "w_click", "w_buy",
    "cl_cnt", "cl_w", "co_cnt", "co_w", "b2b_cnt", "b2b_w", "fw_cnt", "fw_w", "last_cl_w", "last_co_w",
    "rank_nb_click", "rank_nb_buy", "rule_rank_click", "rule_rank_buy",
    "s_len", "s_unique", "s_dur", "s_carts", "s_orders",
    "pop_click", "pop_cart", "pop_order",
]


def list_rank(pools: pl.DataFrame, col: str, name: str) -> pl.DataFrame:
    return (pools.select("session", pl.col(col).list.head(N_NB).alias("aid")).explode("aid").drop_nulls("aid")
            .with_columns(pl.int_range(pl.len(), dtype=pl.Int16).over("session").alias(name)))


def last_neighbor_w(last_src: pl.DataFrame, mat: pl.DataFrame, name: str) -> pl.DataFrame:
    return (last_src.join(mat.select("aid_x", "aid_y", "w"), left_on="aid", right_on="aid_x")
            .select("session", pl.col("aid_y").alias("aid"), pl.col("w").alias(name)))


def build_features(visible: pl.DataFrame, mats: dict, rule_rank: dict | None = None,
                   item_pop: pl.DataFrame | None = None) -> pl.DataFrame:
    rule_rank = RULE_RANK if rule_rank is None else rule_rank
    item_pop = ITEM_POP if item_pop is None else item_pop
    rule_like = as_rule_mats(mats, {k: 40 for k in V1_TOPK})
    pools = candidate_pools(visible, rule_like)
    cand = (pools.select("session", aid=pl.concat_list(pl.col("hist").list.head(N_HIST), pl.col("nb_click").list.head(N_NB),
                                                     pl.col("nb_buy").list.head(N_NB)).list.unique(maintain_order=True))
            .explode("aid"))

    n = pl.len().over("session")
    ev = visible.with_columns(pos=pl.int_range(pl.len()).over("session"), s_end=pl.col("ts").max().over("session"), n=n)
    frac = pl.col("pos") / (pl.col("n") - 1).clip(lower_bound=1)
    tw = pl.col("type").replace_strict(TYPE_WEIGHT, return_dtype=pl.Float64)
    item = ev.with_columns(w_click=((2.0 ** (0.1 + 0.9 * frac)) - 1.0) * tw,
                           w_buy=((2.0 ** (0.5 + 0.5 * frac)) - 1.0) * tw).group_by("session", "aid").agg(
        pos_from_end=(pl.col("n").first() - 1 - pl.col("pos").max()),
        secs_since=(pl.col("s_end").first() - pl.col("ts").max()),
        n_click=(pl.col("type") == 0).sum(), n_cart=(pl.col("type") == 1).sum(), n_order=(pl.col("type") == 2).sum(),
        w_click=pl.col("w_click").sum(), w_buy=pl.col("w_buy").sum(),
    ).with_columns(in_hist=pl.lit(1, dtype=pl.Int8))
    sess = ev.group_by("session").agg(
        s_len=pl.len(), s_unique=pl.col("aid").n_unique(), s_dur=pl.col("ts").max() - pl.col("ts").min(),
        s_carts=(pl.col("type") == 1).sum(), s_orders=(pl.col("type") == 2).sum(),
    )
    hist_src = item.select("session", "aid")
    buy_src = item.filter((pl.col("n_cart") + pl.col("n_order")) > 0).select("session", "aid")
    last_src = ev.filter(pl.col("pos") == pl.col("n") - 1).select("session", "aid")

    def votes(src, mat, p):
        return neighbor_counts(src, mat).rename({"cnt": f"{p}_cnt", "wsum": f"{p}_w"})

    df = cand
    for frame in [item, votes(hist_src, mats["clicks_decay"], "cl"), votes(hist_src, mats["carts_orders"], "co"),
                  votes(buy_src, mats["buy2buy"], "b2b"), votes(hist_src, mats["buy_forward"], "fw"),
                  last_neighbor_w(last_src, mats["clicks_decay"], "last_cl_w"),
                  last_neighbor_w(last_src, mats["carts_orders"], "last_co_w"),
                  list_rank(pools, "nb_click", "rank_nb_click"), list_rank(pools, "nb_buy", "rank_nb_buy"),
                  *rule_rank.values()]:
        df = df.join(frame, on=["session", "aid"], how="left")
    df = df.join(sess, on="session", how="left").join(item_pop, on="aid", how="left")
    counts = ["in_hist", "n_click", "n_cart", "n_order", "w_click", "w_buy", "cl_cnt", "cl_w", "co_cnt", "co_w",
              "b2b_cnt", "b2b_w", "fw_cnt", "fw_w", "last_cl_w", "last_co_w", "pop_click", "pop_cart", "pop_order"]
    df = df.with_columns(pl.col(counts).fill_null(0)).with_columns(pl.col(FEATS).cast(pl.Float32))
    return df.select("session", "aid", *FEATS)


FEATS_A = ["past_sess", "cv_cart", "cv_order", "cv_cart_order", "cv_again", "trend7", "cv_order_rel"]
FEATS_B = ["dwell", "span", "n_visits", "in_last_visit", "last_type", "secs_since_cart", "s_visits"]
FEATS_ALL = FEATS + FEATS_A + FEATS_B
VISIT_GAP = 1800


def session_item(visible: pl.DataFrame) -> pl.DataFrame:
    ev = visible.with_columns(
        gap=pl.col("ts").diff().over("session").fill_null(0),
        stay=(pl.col("ts").shift(-1).over("session") - pl.col("ts")),
        s_end=pl.col("ts").max().over("session"),
    ).with_columns(visit=(pl.col("gap") > VISIT_GAP).cast(pl.Int32).cum_sum().over("session")).with_columns(
        last_visit=pl.col("visit").max().over("session"))
    return ev.group_by("session", "aid", maintain_order=True).agg(
        dwell=pl.col("stay").fill_null(0).clip(upper_bound=VISIT_GAP).sum(),        # tempo até o próximo evento
        span=pl.col("ts").max() - pl.col("ts").min(),
        n_visits=pl.col("visit").n_unique(),
        in_last_visit=(pl.col("visit").max() == pl.col("last_visit").first()).cast(pl.Int8),
        last_type=pl.col("type").last(),
        secs_since_cart=pl.col("s_end").first() - pl.col("ts").filter(pl.col("type") == 1).max(),
    )


def build_all(visible: pl.DataFrame, mats: dict) -> pl.DataFrame:
    df = build_features(visible, mats).join(ITEM_CV, on="aid", how="left").join(
        session_item(visible), on=["session", "aid"], how="left")
    visits = visible.group_by("session").agg(s_visits=1 + (pl.col("ts").diff() > VISIT_GAP).sum())
    df = df.join(visits, on="session", how="left").with_columns(
        *[pl.col(c).fill_null(p) for c, p in CV_PRIOR.items()], pl.col("past_sess", "dwell", "span", "n_visits", "in_last_visit").fill_null(0))
    df = df.with_columns(cv_order_rel=pl.col("cv_order") / pl.col("cv_order").mean().over("session"))
    return df.select("session", "aid", pl.col(FEATS_ALL).cast(pl.Float32))


# conferência do grupo B contra laços em Python, em sessões sorteadas com pelo menos 3 eventos
multi = local_val.group_by("session").len().filter(pl.col("len") >= 3).sort("session")
chk = local_val.join(multi.sample(n=min(300, multi.height), seed=SEED), on="session", how="semi")
got = {(r["session"], r["aid"]): r for r in session_item(chk).iter_rows(named=True)}
for (sid,), g in chk.partition_by("session", as_dict=True, maintain_order=True).items():
    rows, visit, want = g.select("aid", "ts", "type").rows(), 0, {}
    for j, (a, ts, ty) in enumerate(rows):
        visit += j > 0 and ts - rows[j - 1][1] > VISIT_GAP
        w = want.setdefault(a, {"dwell": 0, "first": ts, "vis": set(), "cart": None})
        w["dwell"] += min(rows[j + 1][1] - ts, VISIT_GAP) if j + 1 < len(rows) else 0
        w["vis"].add(visit); w["last"], w["ty"] = ts, ty
        w["cart"] = ts if ty == 1 else w["cart"]
    for a, w in want.items():
        r = got.pop((sid, a))
        assert (r["dwell"], r["span"], r["n_visits"], r["in_last_visit"], r["last_type"]) == (
            w["dwell"], w["last"] - w["first"], len(w["vis"]), int(visit in w["vis"]), w["ty"]), (sid, a, r, w)
        assert r["secs_since_cart"] == (None if w["cart"] is None else rows[-1][1] - w["cart"]), (sid, a, r, w)
assert not got
print(f"features de sessão × item conferidas em {chk['session'].n_unique()} sessões")


def add_targets(df: pl.DataFrame) -> pl.DataFrame:
    for t in TYPES:
        pos = (local_labels.filter(pl.col("type") == t).select("session", pl.col("gt").alias("aid")).explode("aid")
               .unique().with_columns(pl.lit(1, dtype=pl.Int8).alias(f"y_{t}")))
        df = df.join(pos, on=["session", "aid"], how="left").with_columns(pl.col(f"y_{t}").fill_null(0))
    return df


def chunked(ids: pl.DataFrame, fn, n_chunks: int = N_CHUNKS):
    for c in range(n_chunks):
        part = ids.filter(pl.col("session") % n_chunks == c)
        yield fn(local_val.join(part, on="session", how="semi"))
        gc.collect()


with step("features (treino)"):
    TRAIN = pl.concat(list(chunked(train_ids, lambda v: add_targets(build_all(v, MATS40)))))
print(f"linhas de treino: {fmt_int(TRAIN.height)} · features: {len(FEATS)} do V2 + {len(FEATS_A)} do grupo A + {len(FEATS_B)} do grupo B")

# %% [markdown]
# ### 5.1 A hipótese faz sentido nos dados?
#
# Antes de treinar: entre os itens **já vistos** na sessão, a taxa de conversão passada separa os que viram pedido?
# Olho só a metade de treino, para não escolher nada com base na avaliação.

# %%
seen = TRAIN.filter((pl.col("in_hist") == 1) & (pl.col("past_sess") >= 20)).select("cv_order", "n_visits", "y_carts", "y_orders")
quint = seen.with_columns(faixa=pl.col("cv_order").qcut(5, labels=["1 (menor)", "2", "3", "4", "5 (maior)"], allow_duplicates=True)).group_by(
    "faixa").agg(pares=pl.len(), conversao_media=pl.col("cv_order").mean(), vira_cart=pl.col("y_carts").mean(),
                 vira_order=pl.col("y_orders").mean()).sort("conversao_media")
display(quint.with_columns(pl.col(pl.Float64, pl.Float32).round(4)))
by_visits = seen.group_by(visitas=pl.col("n_visits").clip(upper_bound=4).cast(pl.Int32)).agg(
    pares=pl.len(), vira_cart=pl.col("y_carts").mean(), vira_order=pl.col("y_orders").mean()).sort("visitas")
display(by_visits.with_columns(pl.col(pl.Float64).round(4)))
del seen

# %% [markdown]
# ## 6. Treino
#
# Mesmos parâmetros, sessões e parada antecipada do V2; só mudam as colunas e a semente. Clicks treina uma vez por conjunto,
# porque pesa 0,1 na nota e não é o alvo. Carts e orders treinam com três sementes no V2 e na V2.1.

# %%
SETS = {"V2": FEATS, "V2 + A": FEATS + FEATS_A, "V2 + B": FEATS + FEATS_B, "V2.1": FEATS_ALL}
PLAN = [(v, t, sd) for t in TYPES for v in SETS for sd in SEEDS
        if (sd == SEED and (t != "clicks" or v in ("V2", "V2.1"))) or (t != "clicks" and v in ("V2", "V2.1"))]
MODELS, TRAIN_INFO = {}, []
TRAIN_FILE = WORK_DIR / "treino_tmp.parquet"      # em disco, para a tabela inteira não ocupar memória durante o treino
TRAIN.write_parquet(TRAIN_FILE)
del TRAIN
gc.collect()
for t in TYPES:
    y = f"y_{t}"
    with step(f"treino {t} ({sum(p[1] == t for p in PLAN)} modelos)"):
        pos_sess = pl.read_parquet(TRAIN_FILE, columns=["session", y]).filter(pl.col(y) > 0).select("session").unique().sort("session")
        pos_sess = pos_sess.sample(n=min(MAX_TRAIN_SESS, pos_sess.height), seed=SEED)
        d = pl.scan_parquet(TRAIN_FILE).join(pos_sess.lazy(), on="session", how="semi").collect().sort("session", maintain_order=True)
        is_valid = (pl.col("session").hash(SEED + 1) % 10 == 0)
        tr, va = d.filter(~is_valid), d.filter(is_valid)
        del d
        grp = lambda x: x.group_by("session", maintain_order=True).len()["len"].to_numpy()
        g_tr, g_va, y_tr, y_va = grp(tr), grp(va), tr[y].to_numpy(), va[y].to_numpy()
        for v, _, sd in [p for p in PLAN if p[1] == t]:
            t0 = time.perf_counter()
            m = lgb.LGBMRanker(**{**LGB_PARAMS, "random_state": sd})
            m.fit(tr.select(SETS[v]).to_numpy(), y_tr, group=g_tr, eval_set=[(va.select(SETS[v]).to_numpy(), y_va)],
                  eval_group=[g_va], eval_at=[20], callbacks=[lgb.early_stopping(30, verbose=False)])
            MODELS[v, t, sd] = m
            TRAIN_INFO.append({"modelo": v, "tipo": t, "semente": sd, "árvores": m.best_iteration_,
                               "ndcg@20 (validação interna)": m.best_score_["valid_0"]["ndcg@20"],
                               "segundos": round(time.perf_counter() - t0, 1)})
            gc.collect()
        del tr, va
        gc.collect()
display(pl.DataFrame(TRAIN_INFO))
TRAIN_FILE.unlink()

# %% [markdown]
# ## 7. Avaliação na outra metade
#
# O recall de um tipo só depende das sessões com rótulo daquele tipo. Por isso cada modelo pontua só essas sessões: a nota
# é a mesma, com bem menos cálculo.

# %%
labels_eval = local_labels.join(eval_ids, on="session", how="semi")
rules_eval = preds_rules.join(labels_eval.select("session", "type"), on=["session", "type"], how="semi")
LAB_IDS = {t: labels_eval.filter(pl.col("type") == t).select("session") for t in TYPES}


def rank_chunk(visible: pl.DataFrame) -> list[pl.DataFrame]:
    feats, out = build_all(visible, MATS40), []
    for t in TYPES:
        f = feats.join(LAB_IDS[t], on="session", how="semi")
        if not f.height:
            continue
        ids = f.select("session", "aid")
        for (v, tt, sd), m in MODELS.items():
            if tt == t:
                out.append(ids.with_columns(score=pl.Series(m.predict(f.select(SETS[v]).to_numpy())))
                           .sort(["session", "score"], descending=[False, True])
                           .group_by("session", maintain_order=True).agg(pl.col("aid").head(K).alias("pred"))
                           .select("session", "pred", type=pl.lit(t), modelo=pl.lit(v), semente=pl.lit(sd)))
    return out


with step("avaliação"):
    ranked = pl.concat([x for part in chunked(eval_ids, rank_chunk) for x in part])

base = (labels_eval.select("session", "type", denom=pl.col("gt").list.len().clip(upper_bound=K))
        .sort("session", "type").with_row_index("row"))
type_idx = base["type"].replace_strict({t: i for i, t in enumerate(TYPES)}, return_dtype=pl.Int8).to_numpy()
sess_idx = base["session"].rank("dense").cast(pl.Int64).to_numpy() - 1
denom = base["denom"].to_numpy().astype(np.float64)
TYPE_W = np.array([WEIGHTS[t] for t in TYPES])


def row_hits(preds: pl.DataFrame) -> np.ndarray:
    return (base.join(labels_eval, on=["session", "type"]).join(preds, on=["session", "type"], how="left")
            .with_columns(h=pl.col("pred").list.head(K).list.set_intersection(pl.col("gt")).list.len()
                          .fill_null(0).clip(upper_bound=K))
            .sort("row")["h"].to_numpy().astype(np.float64))


def recalls(hits, w=None):
    w = np.ones_like(hits) if w is None else w
    return np.bincount(type_idx, weights=w * hits, minlength=3) / np.maximum(
        np.bincount(type_idx, weights=w * denom, minlength=3), 1e-12)


def model_hits(v: str, sd: int) -> np.ndarray:
    """Acertos por linha. Tipo sem modelo próprio usa o do V2 (clicks de A, B e das outras sementes)."""
    picks = [(v if (v, t, sd) in MODELS else (v if (v, t, SEED) in MODELS else "V2"),
              t, sd if (v, t, sd) in MODELS else SEED) for t in TYPES]
    lists = pl.concat([ranked.filter((pl.col("modelo") == a) & (pl.col("type") == t) & (pl.col("semente") == b)) for a, t, b in picks])
    full = lists.select("session", "type", "pred").join(rules_eval.rename({"pred": "rule"}), on=["session", "type"], how="right")
    return row_hits(full.select("session", "type", pred=pl.concat_list(
        pl.col("pred").fill_null(pl.lit([], dtype=pl.List(pl.Int32))), "rule").list.unique(maintain_order=True).list.head(K)))


H = {("V1.1", SEED): row_hits(rules_eval)}
H |= {(v, SEED): model_hits(v, SEED) for v in SETS}
H |= {(v, sd): model_hits(v, sd) for v in ("V2", "V2.1") for sd in SEEDS[1:]}


def as_row(name, r):
    return {"modelo": name, **dict(zip(TYPES, map(float, r))), "nota": float(TYPE_W @ r)}


res = pl.DataFrame([as_row(v, recalls(H[v, SEED])) for v in ["V1.1", *SETS]])
display(res.with_columns(pl.col(pl.Float64).round(4)))
if REAL_DATA:       # o V2 tem de repetir o notebook 04
    ref = dict(zip(res["modelo"], res["nota"]))
    assert abs(ref["V1.1"] - REF_HALF["V1.1"]) < 5e-4 and abs(ref["V2"] - REF_HALF["V2"]) < 1e-3, (ref, REF_HALF)

# %% [markdown]
# ### 7.1 O ganho é real? Acaso das sessões e acaso do treino

# %%
rng = np.random.default_rng(123)
n_sess = int(sess_idx.max()) + 1
names = ["V2 + A", "V2 + B", "V2.1"]
boot = {v: [] for v in names}
with step("bootstrap"):
    for _ in range(N_BOOT):
        w = rng.poisson(1.0, n_sess).astype(np.float64)[sess_idx]
        r0 = recalls(H["V2", SEED], w)
        for v in names:
            boot[v].append(recalls(H[v, SEED], w) - r0)
gain_rows = []
for v in names:
    d, b = recalls(H[v, SEED]) - recalls(H["V2", SEED]), np.array(boot[v])
    for label, pt, smp in [("nota", TYPE_W @ d, b @ TYPE_W), *[(t, d[i], b[:, i]) for i, t in enumerate(TYPES)]]:
        lo, hi = np.percentile(smp, [2.5, 97.5])
        gain_rows.append({"modelo": v, "medida": label, "ganho": float(pt), "ic_2_5": float(lo), "ic_97_5": float(hi)})
gains = pl.DataFrame(gain_rows)
display(gains.with_columns(pl.col(pl.Float64).round(4)))

seed_rows = []
for sd in SEEDS:
    a, b = recalls(H["V2", sd]), recalls(H["V2.1", sd])
    seed_rows.append({"semente": sd, "V2 nota": float(TYPE_W @ a), "V2.1 nota": float(TYPE_W @ b), "ganho nota": float(TYPE_W @ (b - a)),
                      "ganho carts": float(b[1] - a[1]), "ganho orders": float(b[2] - a[2])})
seeds = pl.DataFrame(seed_rows)
display(seeds.with_columns(pl.col(pl.Float64).round(4)))
print(f"variação do V2 só por trocar a semente (máx − mín): {seeds['V2 nota'].max() - seeds['V2 nota'].min():.4f}")

main = gains.filter((pl.col("modelo") == "V2.1") & (pl.col("medida") == "nota")).row(0, named=True)
cond1 = main["ic_2_5"] > 0
cond2 = bool((seeds["ganho carts"] > 0).all() and (seeds["ganho orders"] > 0).all())
DECISION = "adotar a V2.1" if cond1 and cond2 else "manter o V2"
print(f"V2.1 − V2: {main['ganho']:+.4f} (IC 95%: {main['ic_2_5']:+.4f} a {main['ic_97_5']:+.4f}) · IC acima de zero: {cond1} · "
      f"carts e orders positivos nas 3 sementes: {cond2} → {DECISION}")

# %%
fig, ax = plt.subplots(figsize=(9, 2.8))
g = gains.filter(pl.col("medida") == "nota")
for i, r in enumerate(g.iter_rows(named=True)):
    ax.plot([r["ic_2_5"], r["ic_97_5"]], [i, i], color=COLORS["clicks"], lw=2)
    ax.plot(r["ganho"], i, "o", ms=8, color=COLORS["clicks"], markeredgecolor="white")
    ax.annotate(f"{r['ganho']:+.4f}".replace(".", ","), (r["ganho"], i), xytext=(0, 9), textcoords="offset points", ha="center", color=INK)
ax.axvline(0, color=INK_2, lw=1)
ax.set_yticks(range(g.height), ["A · conversão do item", "B · sessão × item", "V2.1 (A + B)"])
ax.set_ylim(-0.5, g.height - 0.3)
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:+.4f}".replace(".", ",")))
ax.grid(axis="y", visible=False)
ax.set_title("Ganho na nota sobre o V2 (ponto e IC de 95%)")
plt.tight_layout()
show("v21_01_ganhos")

# %% [markdown]
# ### 7.2 Onde o ganho aparece, por tipo e tamanho de sessão
#
# No notebook 04, os pontos fracos eram carts e orders em sessões com 16 ou mais eventos.

# %%
vis_len = local_val.group_by("session").agg(n=pl.len())
bucket = base.join(vis_len, on="session", how="left").sort("row").select(
    b=pl.when(pl.col("n") <= 1).then(0).when(pl.col("n") <= 3).then(1).when(pl.col("n") <= 7).then(2)
    .when(pl.col("n") <= 15).then(3).otherwise(4))["b"].to_numpy()
cut_rows = []
for ti, t in enumerate(TYPES):
    for bi, b in enumerate(["1", "2–3", "4–7", "8–15", "16+"]):
        m = (type_idx == ti) & (bucket == bi)
        if m.any():
            r = {v: float(H[v, SEED][m].sum() / denom[m].sum()) for v in ("V1.1", "V2", "V2.1")}
            cut_rows.append({"tipo": t, "histórico visível": b, "linhas": int(m.sum()), **r, "ganho": r["V2.1"] - r["V2"]})
cut = pl.DataFrame(cut_rows)
display(cut.with_columns(pl.col(pl.Float64).round(4)))

# %% [markdown]
# ### 7.3 O que a V2.1 usa: fração do ganho por feature nova

# %%
IMPORTANCE = {t: dict(zip(FEATS_ALL, map(float, MODELS["V2.1", t, SEED].booster_.feature_importance("gain")))) for t in TYPES}
imp = pl.DataFrame([{"feature": f, "grupo": "A" if f in FEATS_A else "B",
                     **{t: IMPORTANCE[t][f] / sum(IMPORTANCE[t].values()) for t in TYPES}} for f in FEATS_A + FEATS_B])
display(imp.sort("orders", descending=True).with_columns(pl.col(pl.Float64).round(4)))

# %% [markdown]
# ## 8. Resultados salvos

# %%
display(pl.DataFrame(STEP_LOG))
print(f"Tempo total: {sum(x['segundos'] for x in STEP_LOG) / 60:,.1f} min · "
      f"pico real de memória do processo: {max(x['pico_gb'] for x in STEP_LOG):,.1f} GB")
RESULTS.update({
    "versoes": {"python": platform.python_version(), "polars": pl.__version__, "lightgbm": lgb.__version__},
    "params": {"M": M, "visit_gap": VISIT_GAP, "sementes": SEEDS, "lgb": LGB_PARAMS, "n_boot": N_BOOT, "A": FEATS_A, "B": FEATS_B},
    "taxas_gerais": CV_PRIOR, "conversao_por_faixa": quint.to_dicts(), "por_visitas": by_visits.to_dicts(),
    "resultados": res.to_dicts(), "ganhos_sobre_v2": gains.to_dicts(), "sementes": seeds.to_dicts(), "decisao": DECISION,
    "por_tipo_e_tamanho": cut.to_dicts(), "treino": TRAIN_INFO, "importancia_v21": IMPORTANCE, "custo": STEP_LOG,
})
_ = (WORK_DIR / "results_v21.json").write_text(json.dumps(RESULTS, indent=2, ensure_ascii=False, default=str))
ranked.filter((pl.col("modelo") == "V2.1") & (pl.col("semente") == SEED)).write_parquet(WORK_DIR / "listas_V21_avaliacao.parquet")

# %% [markdown]
# ## 9. Limitações
#
# - A conversão vem só das semanas anteriores, mas as matrizes, as regras e a popularidade do V2 usam eventos visíveis da
#   própria semana avaliada, como no protocolo da competição.
# - Taxa de conversão diz o que *costuma* ser comprado depois de visto. Não diz que recomendar o item causa a compra.
# - Sem busca de hiperparâmetros: `M = 20` e o corte de 30 min por visita são escolhas razoáveis, não ajustadas.
# - A metade de avaliação já serviu para avaliar o V2. Com uma comparação principal definida antes, o risco de escolher por
#   sorte é pequeno, mas cresce a cada experimento novo na mesma metade.
