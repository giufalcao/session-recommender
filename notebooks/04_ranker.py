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
# # OTTO V2: ranker LightGBM sobre os candidatos de co-visitação
#
# **Série OTTO, notebook 4 de 5** · anterior: [03 · V1.1 ablações](03_ablacoes.py) · próximo: [05 · V2.1 conversão](05_conversao.py)
#
# > **Versão corrigida (23/12/2026).** Nas versões anteriores, um bug no filtro das últimas 30 ações deixava fora das matrizes toda
# > sessão com menos de 30 eventos. Tudo aqui foi recalculado com as matrizes novas.
#
# **Ponto de partida** ([notebook 03](03_ablacoes.py)): as regras V1.1
# usam só votos das matrizes e recência. Matrizes de 40 vizinhos trazem mais candidatos bons do que elas aproveitam. As regras usam só 20 vagas e uma ordem fixa; um modelo pode aprender a ordem a partir de sinais.
#
# **O que este notebook faz:**
#
# 1. Gera até 120 candidatos por sessão: histórico, vizinhos de clicks e vizinhos de compra (matrizes do notebook 03).
# 2. Calcula features do par sessão × candidato: histórico do item na sessão, votos de cada matriz, sessão e popularidade.
# 3. Treina um LightGBM `lambdarank` por tipo (clicks, carts, orders).
# 4. Compara com as regras V1.1 nas **mesmas** sessões, com bootstrap pareado.
#
# **Como treinar sem vazar:** as matrizes nunca usam rótulos. Divido as sessões de validação em duas metades por sessão:
# o ranker treina com os rótulos de uma metade e é avaliado na outra. As regras V1.1 são avaliadas na mesma metade.
#
# A posição de cada candidato na lista das regras V1.1 entra como feature: o modelo parte do que as regras já sabem.
#
# **Regra de decisão, escrita antes:** o ranker substitui as regras se o intervalo de 95% do ganho ficar todo acima de zero.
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
from IPython.display import Markdown, display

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
N_LAT = int(os.environ.get("OTTO_N_LAT", 1000))                             # sessões na medida de tempo, uma por vez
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
    N_CATALOG = train["aid"].n_unique()
    del local_val_full, train, test, local_train
    gc.collect()
print(f"validação: {fmt_int(local_val['session'].n_unique())} sessões")
REAL_DATA = local_val["session"].n_unique() > 1_000_000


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
# **Candidatos:** até 40 itens do histórico (do mais recente), mais os 40 primeiros vizinhos de clicks e os 40 primeiros
# vizinhos de compra (mesmas listas das regras, com matrizes de 40 vizinhos). Sem populares: eles só completam a lista
# no fim, como nas regras.
#
# **Features**, todas calculadas só com a parte visível da sessão:
#
# | Grupo | Features |
# |---|---|
# | item na sessão | está no histórico, posição a partir do fim, segundos desde a última interação, nº de clicks/carts/orders, scores de recência × tipo das regras |
# | votos das matrizes | contagem e soma dos pesos em `clicks_decay`, `carts_orders`, `buy2buy`, `buy_forward`; peso como vizinho do **último** item |
# | posição nas listas | posição nas listas de vizinhos de clicks e de compra; posição na lista final das regras V1.1 |
# | sessão | nº de eventos, itens únicos, duração, nº de carts e orders |
# | item | popularidade na semana de validação (clicks, carts, orders) |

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
    TRAIN = pl.concat(list(chunked(train_ids, lambda v: add_targets(build_features(v, MATS40)))))
print(f"linhas de treino: {fmt_int(TRAIN.height)} · candidatos por sessão: {TRAIN.height / train_ids.height:,.1f}")
display(TRAIN.select([pl.col(f"y_{t}").mean().alias(f"positivos {t}") for t in TYPES]))

# %% [markdown]
# ## 6. Treino: um LightGBM `lambdarank` por tipo
#
# Para cada tipo, só servem sessões com pelo menos um positivo entre os candidatos: sem positivo, não há o que ordenar.
# Separo 10% dessas sessões para a parada antecipada (NDCG@20).

# %%
MODELS, IMPORTANCE, TRAIN_INFO = {}, {}, {}
for t in TYPES:
    y = f"y_{t}"
    with step(f"treino {t}"):
        pos_sess = TRAIN.group_by("session").agg(pl.col(y).max()).filter(pl.col(y) > 0).select("session")
        pos_sess = pos_sess.sample(n=min(MAX_TRAIN_SESS, pos_sess.height), seed=SEED)
        d = TRAIN.join(pos_sess, on="session", how="semi").sort("session")
        is_valid = (pl.col("session").hash(SEED + 1) % 10 == 0)
        tr, va = d.filter(~is_valid), d.filter(is_valid)
        grp = lambda x: x.group_by("session", maintain_order=True).len()["len"].to_numpy()
        model = lgb.LGBMRanker(**LGB_PARAMS)
        model.fit(tr.select(FEATS).to_numpy(), tr[y].to_numpy(), group=grp(tr),
                  eval_set=[(va.select(FEATS).to_numpy(), va[y].to_numpy())], eval_group=[grp(va)],
                  eval_at=[20], callbacks=[lgb.early_stopping(30, verbose=False)])
        MODELS[t] = model
        IMPORTANCE[t] = dict(zip(FEATS, model.booster_.feature_importance("gain")))
        TRAIN_INFO[t] = {"sessões": pos_sess.height, "linhas": d.height, "árvores": model.best_iteration_,
                         "ndcg@20 (validação interna)": model.best_score_["valid_0"]["ndcg@20"]}
        del d, tr, va
        gc.collect()
display(pl.DataFrame([{"tipo": t, **v} for t, v in TRAIN_INFO.items()]))
del TRAIN
gc.collect()

# %% [markdown]
# ## 7. Avaliação na outra metade
#
# Para cada sessão de avaliação: o ranker ordena os candidatos de cada tipo, fico com os 20 primeiros e, se faltar,
# completo com a lista das regras V1.1. Meço também o **teto** destes candidatos (ordenação perfeita).

# %%
rules_eval = preds_rules.join(eval_ids, on="session", how="semi")


PART_S = {"candidatos e features": 0.0, "LightGBM (3 modelos)": 0.0}


def rank_chunk(visible: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    t0 = time.perf_counter()
    feats = build_features(visible, MATS40)
    X = feats.select(FEATS).to_numpy()
    PART_S["candidatos e features"] += time.perf_counter() - t0
    out, ceil = [], []
    for t in TYPES:
        t0 = time.perf_counter()
        score = MODELS[t].predict(X)
        PART_S["LightGBM (3 modelos)"] += time.perf_counter() - t0
        scored = feats.select("session", "aid").with_columns(score=pl.Series(score))
        out.append(scored.sort(["session", "score"], descending=[False, True])
                   .group_by("session", maintain_order=True).agg(pl.col("aid").head(K).alias("pred"))
                   .with_columns(type=pl.lit(t)))
        ceil.append(feats.group_by("session").agg(pl.col("aid").alias("pred")).with_columns(type=pl.lit(t)))
    return pl.concat(out), pl.concat(ceil)


with step("avaliação (ranker)"):
    parts = list(chunked(eval_ids, rank_chunk))
    ranked = pl.concat([p[0] for p in parts]).select("session", "type", "pred")
    cand_lists = pl.concat([p[1] for p in parts]).select("session", "type", "pred")
    del parts
    preds_ranker = (ranked.join(rules_eval.rename({"pred": "rule"}), on=["session", "type"], how="right")
                    .select("session", "type",
                            pred=pl.concat_list(pl.col("pred").fill_null(pl.lit([], dtype=pl.List(pl.Int32))), "rule")
                            .list.unique(maintain_order=True).list.head(K)))

labels_eval = local_labels.join(eval_ids, on="session", how="semi")
res = pl.DataFrame([
    {"variante": "V1.1 · regras", **recall_at_k(rules_eval, labels_eval)},
    {"variante": "V2 · ranker", **recall_at_k(preds_ranker, labels_eval)},
    {"variante": "teto dos candidatos", **recall_at_k(cand_lists, labels_eval, truncate=False)},
]).rename({"score": "nota"})
display(res.with_columns(pl.col(pl.Float64).round(4)))

# %%
r1, r2, rc = (res.row(i, named=True) for i in range(3))
gap = {t: WEIGHTS[t] * (rc[t] - r2[t]) for t in TYPES}
display(Markdown(f"""**Leitura.** Na metade de avaliação ({fmt_int(eval_ids.height)} sessões), o **ranker marca {br(r2['nota'])}** contra {br(r1['nota'])} das regras V1.1
({br(r2['nota'] - r1['nota'], 4, True)}). Por tipo: {', '.join(f"{t} {br(r1[t], 3)} → {br(r2[t], 3)}" for t in TYPES)}. As regras dão
{br(rec_rules_full['score'])} na validação inteira. O teto destes candidatos é {br(rc['nota'], 3)}; o ranker fecha
{(r2['nota'] - r1['nota']) / (rc['nota'] - r1['nota']):.0%} da distância até ele. Já com os pesos da métrica, a folga que resta é:
{', '.join(f"{t} {br(gap[t], 3)}" for t in sorted(gap, key=gap.get, reverse=True))}."""))

# %% [markdown]
# ### 7.1 O ganho é real? Bootstrap pareado e cortes por tamanho de sessão

# %%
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


def score_from(hits, w=None, mask=None):
    w = np.ones_like(hits) if w is None else w
    if mask is not None:
        w = w * mask
    h = np.bincount(type_idx, weights=w * hits, minlength=3)
    d = np.bincount(type_idx, weights=w * denom, minlength=3)
    return float((TYPE_W * h / np.maximum(d, 1e-12)).sum())


H = {"V1.1": row_hits(rules_eval), "V2": row_hits(preds_ranker)}
rng = np.random.default_rng(123)
n_sess = int(sess_idx.max()) + 1
diffs = []
for _ in range(N_BOOT):
    w = rng.poisson(1.0, n_sess).astype(np.float64)[sess_idx]
    diffs.append(score_from(H["V2"], w) - score_from(H["V1.1"], w))
gain = score_from(H["V2"]) - score_from(H["V1.1"])
lo, hi = np.percentile(diffs, [2.5, 97.5])
print(f"ganho do ranker: {gain:+.4f} (IC 95%: {lo:+.4f} a {hi:+.4f}) → "
      f"{'adotar o ranker' if lo > 0 else 'manter as regras'}")

vis_len = local_val.group_by("session").agg(n=pl.len())
bucket = base.join(vis_len, on="session", how="left").sort("row").select(
    b=pl.when(pl.col("n") <= 1).then(0).when(pl.col("n") <= 3).then(1).when(pl.col("n") <= 7).then(2)
    .when(pl.col("n") <= 15).then(3).otherwise(4))["b"].to_numpy()
by_bucket = pl.DataFrame([
    {"histórico visível": name, "V1.1": score_from(H["V1.1"], mask=(bucket == i) * 1.0),
     "V2": score_from(H["V2"], mask=(bucket == i) * 1.0)}
    for i, name in enumerate(["1", "2–3", "4–7", "8–15", "16+"])
]).with_columns(ganho=pl.col("V2") - pl.col("V1.1"))
display(by_bucket.with_columns(pl.col(pl.Float64).round(4)))

# %% [markdown]
# ### 7.2 O que o modelo usa: importância por ganho

# %%
fig, axes = plt.subplots(1, 3, figsize=(13, 5), sharey=False)
for ax, t in zip(axes, TYPES):
    imp = sorted(IMPORTANCE[t].items(), key=lambda kv: kv[1])[-12:]
    total = sum(IMPORTANCE[t].values())
    ax.barh([k for k, _ in imp], [v / total for _, v in imp], color=COLORS[t], height=0.7)
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
    ax.set_title(t)
    ax.grid(axis="y", visible=False)
fig.suptitle("Importância das features (fração do ganho total, 12 maiores por modelo)", x=0.01, ha="left",
             fontweight="bold", fontsize=12)
plt.tight_layout()
show("v2_01_importancia")

# %%
top = lambda t: ", ".join(f"`{k}` {v / sum(IMPORTANCE[t].values()):.0%}" for k, v in sorted(IMPORTANCE[t].items(), key=lambda kv: -kv[1])[:4])
display(Markdown("**Leitura.** Maiores fatias do ganho:\n\n" + "\n".join(f"- **{t}:** {top(t)}" for t in TYPES)))

# %% [markdown]
# ## 8. O que falta para escolher um modelo
#
# A nota sozinha não decide qual modelo usar. Aqui meço, nas **mesmas** sessões de avaliação: o baseline B2 (notebook 01),
# onde cada modelo falha por tipo e tamanho de sessão, quanto cada um concentra em itens populares e quanto custa prever.
#
# ### 8.1 B2, V1.1 e V2 na mesma metade, por tipo e tamanho de sessão

# %%
with step("B2"):
    per_aid = history_frames(local_val)
    pops = {t: lit_list(popular(local_val, TYPE2ID[t])) for t in TYPES}
    b2_wide = ranked_list(per_aid, "last", "hist").join(ranked_list(per_aid, "w_click", "hw"), on="session").select(
        "session",
        clicks=pl.concat_list("hist", pops["clicks"]).list.unique(maintain_order=True).list.head(K),
        carts=pl.concat_list("hw", pops["carts"]).list.unique(maintain_order=True).list.head(K),
        orders=pl.concat_list("hw", pops["orders"]).list.unique(maintain_order=True).list.head(K),
    )
    preds_b2 = b2_wide.unpivot(index="session", variable_name="type", value_name="pred")
    rec_b2_full = recall_at_k(preds_b2, local_labels)
    b2_eval = preds_b2.join(eval_ids, on="session", how="semi")
    del per_aid, b2_wide, preds_b2
print("B2 na validação inteira:", {k: round(v, 4) for k, v in rec_b2_full.items()})
if REAL_DATA:
    assert abs(rec_b2_full["score"] - 0.4829) < 5e-4, rec_b2_full

LISTS = {"B2": b2_eval, "V1.1": rules_eval, "V2": preds_ranker}
H["B2"] = row_hits(b2_eval)
three = pl.DataFrame([{"modelo": m, **recall_at_k(p, labels_eval)} for m, p in LISTS.items()])
display(three.with_columns(pl.col(pl.Float64).round(4)))

BUCKETS = ["1", "2–3", "4–7", "8–15", "16+"]
cut = pl.DataFrame([
    {"tipo": t, "histórico visível": b, "linhas": int(m.sum()),
     **{v: float(H[v][m].sum() / denom[m].sum()) if m.any() else None for v in LISTS}}
    for ti, t in enumerate(TYPES) for bi, b in enumerate(BUCKETS)
    for m in [(type_idx == ti) & (bucket == bi)]
])
display(cut.with_columns(pl.col(pl.Float64).round(4)))

# %% [markdown]
# ### 8.2 Viés de popularidade
#
# "Mais populares" é o 1% do catálogo com mais eventos visíveis na semana de validação. A referência é a fatia dos próprios
# eventos visíveis que cai nesses itens: acima dela, o modelo concentra mais do que as pessoas.

# %%
item_n = local_val.group_by("aid").len("n").sort(["n", "aid"], descending=[True, False])
top1 = item_n.head(max(1, N_CATALOG // 100)).select("aid", top=pl.lit(1, dtype=pl.Int8))
ref_top1 = local_val.join(top1, on="aid", how="semi").height / local_val.height
hist_eval = local_val.join(eval_ids, on="session", how="semi").select("session", "aid").unique().with_columns(h=pl.lit(1, dtype=pl.Int8))
pop_rows = []
with step("popularidade"):
    for m, p in LISTS.items():
        for t in TYPES:
            d = (p.filter(pl.col("type") == t).select("session", aid="pred").explode("aid")
                 .join(top1, on="aid", how="left").join(hist_eval, on=["session", "aid"], how="left"))
            by_item = d.group_by("aid").len("k").sort("k", descending=True)
            pop_rows.append({
                "modelo": m, "tipo": t, "no 1% mais popular": d["top"].fill_null(0).mean(),
                "idem, fora do histórico": d.filter(pl.col("h").is_null())["top"].fill_null(0).mean(),
                "já no histórico": d["h"].fill_null(0).mean(),
                "20 itens mais recomendados": by_item.head(20)["k"].sum() / d.height,
                "catálogo coberto": by_item.height / N_CATALOG,
            })
            del d, by_item
popularity = pl.DataFrame(pop_rows)
print(f"catálogo do treino: {fmt_int(N_CATALOG)} itens · referência: {ref_top1:.1%} dos eventos visíveis estão no 1% mais popular")
display(popularity.with_columns(pl.col(pl.Float64).round(4)))

# %% [markdown]
# ### 8.3 Tempo por sessão e tamanho dos artefatos
#
# Em lote, uma junção atende milhares de sessões. Numa API, cada pedido traz **uma** sessão. Simulo isso: indexo as matrizes
# por item, busco só as linhas dos itens da sessão e rodo o mesmo código das regras e do ranker, uma sessão por vez.
#
# É uma **aproximação**: sem rede, sem pedidos simultâneos e com polars, que não foi feito para tabelas minúsculas. Serve para
# comparar os modelos entre si, não para prometer uma latência. Confiro que as listas são as mesmas do cálculo em lote
# (no V2, itens com o mesmo score podem trocar de ordem entre si).

# %%
class RowIndex:
    """Tabela ordenada pela chave; busca as linhas de um conjunto de chaves por busca binária."""
    def __init__(self, df: pl.DataFrame, key: str):
        self.df = df.sort(key, maintain_order=True).rechunk()
        self.keys = self.df[key].to_numpy()

    def get(self, ids: np.ndarray) -> pl.DataFrame:
        lo, hi = np.searchsorted(self.keys, ids, "left"), np.searchsorted(self.keys, ids, "right")
        rows = np.concatenate([np.arange(a, b) for a, b in zip(lo, hi)]) if len(ids) else np.empty(0, dtype=np.int64)
        return self.df[rows]


def serve_b2(v: pl.DataFrame) -> dict:
    pa = history_frames(v)
    rec, wei = ranked_list(pa, "last", "l")["l"][0].to_list(), ranked_list(pa, "w_click", "l")["l"][0].to_list()
    return {t: list(dict.fromkeys((rec if t == "clicks" else wei) + POP_LISTS[t]))[:K] for t in TYPES}


def serve_rules(v: pl.DataFrame, small: dict) -> pl.DataFrame:
    return apply_rules(candidate_pools(v, as_rule_mats(small, V1_TOPK)), pop_clicks_val, pop_orders_val)


def serve_v11(v: pl.DataFrame) -> dict:
    small = {n: ix.get(np.unique(v["aid"].to_numpy())) for n, ix in MAT_IX.items()}
    return dict(serve_rules(v, small).select("type", "pred").iter_rows())


def serve_v2(v: pl.DataFrame) -> dict:
    hist = np.unique(v["aid"].to_numpy())
    small = {n: ix.get(hist) for n, ix in MAT_IX.items()}
    rules = serve_rules(v, small)
    near = np.unique(np.concatenate([hist, *[m["aid_y"].to_numpy() for m in small.values()]]))
    f = build_features(v, small, rule_ranks(rules), POP_IX.get(near))
    X, aids, rule = f.select(FEATS).to_numpy(), f["aid"].to_numpy(), dict(rules.select("type", "pred").iter_rows())
    out = {}
    for t in TYPES:
        score = MODELS[t].predict(X)
        LAST[t] = (aids, score)
        out[t] = list(dict.fromkeys(aids[np.argsort(-score, kind="stable")][:K].tolist() + rule[t]))[:K]
    return out


LAST: dict = {}


def same_list(m: str, t: str, a: list[int], b: list[int]) -> bool:
    if a == b or m != "V2":
        return a == b
    sc = dict(zip(LAST[t][0].tolist(), LAST[t][1].round(9).tolist()))      # empates de score podem trocar de ordem
    return [sc.get(x) for x in a] == [sc.get(x) for x in b]


with step("índices para servir"):
    POP_LISTS = {t: popular(local_val, TYPE2ID[t]) for t in TYPES}
    MAT_IX = {n: RowIndex(m, "aid_x") for n, m in MATS40.items()}
    POP_IX = RowIndex(ITEM_POP, "aid")

sizes = pl.DataFrame([
    {"modelo": "V1.1", "artefato": "4 matrizes (15 a 20 vizinhos)",
     "GB": sum(m.filter(pl.col("rank") < V1_TOPK[n]).estimated_size() for n, m in MATS40.items()) / 1e9},
    {"modelo": "V2", "artefato": "4 matrizes (40 vizinhos)", "GB": sum(m.estimated_size() for m in MATS40.values()) / 1e9},
    {"modelo": "V2", "artefato": "3 modelos LightGBM (texto)",
     "GB": sum(len(m.booster_.model_to_string()) for m in MODELS.values()) / 1e9},
    {"modelo": "V2", "artefato": "popularidade por item", "GB": ITEM_POP.estimated_size() / 1e9},
])
display(sizes.with_columns(pl.col("GB").round(4)))

lat_ids = eval_ids.sort("session").sample(n=min(N_LAT, eval_ids.height), seed=SEED)
sess_of = local_val.join(lat_ids, on="session", how="semi").partition_by("session", as_dict=True, maintain_order=True)
batch = {m: {(s, t): p for s, t, p in d.join(lat_ids, on="session", how="semi").select("session", "type", "pred").iter_rows()}
         for m, d in LISTS.items()}
lat_rows, same = [], {}
with step("tempo por sessão"):
    for m, fn in [("B2", serve_b2), ("V1.1", serve_v11), ("V2", serve_v2)]:
        for v in list(sess_of.values())[:20]:      # aquecimento, fora da medida
            fn(v)
        ms, eq = [], []
        for (s,), v in sess_of.items():
            t0 = time.perf_counter()
            r = fn(v)
            ms.append((time.perf_counter() - t0) * 1e3)
            eq += [same_list(m, t, r[t], batch[m][(s, t)]) for t in TYPES]
        same[m] = float(np.mean(eq))
        lat_rows.append({"modelo": m, "sessões": len(ms), "p50 (ms)": float(np.percentile(ms, 50)),
                         "p95 (ms)": float(np.percentile(ms, 95)), "p99 (ms)": float(np.percentile(ms, 99)),
                         "listas iguais ao lote": same[m]})
latency = pl.DataFrame(lat_rows)
display(latency.with_columns(pl.col(pl.Float64).round(3)))
if min(same.values()) < 0.98:                     # avisa sem derrubar um run de 1 h; a fração fica salva no JSON
    print("ATENÇÃO: listas diferentes do lote, não usar estes tempos:", same)

batch_cost = pl.DataFrame([{"parte da previsão em lote do V2": k, "segundos": v, "ms por sessão": v / eval_ids.height * 1e3}
                           for k, v in PART_S.items()])
display(batch_cost.with_columns(pl.col(pl.Float64).round(3)))

for m, p in LISTS.items():                         # listas salvas: novas análises não exigem outro run
    p.write_parquet(WORK_DIR / f"listas_{m.replace('.', '')}_avaliacao.parquet")

# %% [markdown]
# ## 9. Custo e resultados salvos

# %%
display(pl.DataFrame(STEP_LOG))
print(f"Tempo total: {sum(s['segundos'] for s in STEP_LOG) / 60:,.1f} min · "
      f"pico real de memória do processo: {max(s['pico_gb'] for s in STEP_LOG):,.1f} GB")
RESULTS.update({
    "versoes": {"python": platform.python_version(), "polars": pl.__version__, "lightgbm": lgb.__version__},
    "params": {"n_hist": N_HIST, "n_nb": N_NB, "lgb": LGB_PARAMS, "train_click_sess": TRAIN_CLICK_SESS,
               "max_train_sess": MAX_TRAIN_SESS, "n_boot": N_BOOT},
    "regras_v11_validacao_inteira": rec_rules_full,
    "resultados_metade_avaliacao": res.to_dicts(),
    "ganho": {"ponto": gain, "ic_2_5": lo, "ic_97_5": hi},
    "por_tamanho": by_bucket.to_dicts(),
    "treino": TRAIN_INFO,
    "importancia": {t: {k: float(v) for k, v in imp.items()} for t, imp in IMPORTANCE.items()},
    "b2_validacao_inteira": rec_b2_full,
    "mesma_metade": three.to_dicts(),
    "por_tipo_e_tamanho": cut.to_dicts(),
    "popularidade": {"catalogo": N_CATALOG, "referencia_top1pct": ref_top1, "modelos": popularity.to_dicts()},
    "tempo_por_sessao": latency.to_dicts(),
    "partes_do_lote_v2_s": PART_S,
    "tamanho_artefatos": sizes.to_dicts(),
    "custo": STEP_LOG,
})
_ = (WORK_DIR / "results_v2.json").write_text(json.dumps(RESULTS, indent=2, ensure_ascii=False, default=str))

# %% [markdown]
# ## 10. Conclusões

# %%
bg = {r["histórico visível"]: r["ganho"] for r in by_bucket.iter_rows(named=True)}
lat = {r["modelo"]: r["p95 (ms)"] for r in lat_rows}
display(Markdown(f"""
| | |
|---|---|
| Nota local (metade de avaliação) | **V2 = {br(r2['nota'])}** contra V1.1 = {br(r1['nota'])} ({br(gain, 4, True)}, IC 95% {br(lo, 4, True)} a {br(hi, 4, True)}) |
| Decisão pela regra | {'adotar o ranker' if lo > 0 else 'manter as regras'} |
| Ganho por tamanho de sessão | {' · '.join(f"{k}: {br(v, 4, True)}" for k, v in bg.items())} |
| Teto dos candidatos | {br(rc['nota'], 3)} |
| Tempo por sessão, p95 (só cálculo) | {' · '.join(f"{k} {br(v, 1)} ms" for k, v in lat.items())} |
| Memória | pico de {max(s['pico_gb'] for s in STEP_LOG):.0f} GB |
"""))

# %% [markdown]
# **Limitações**
#
# - A nota é medida em metade da validação. A V1.1 está nas mesmas sessões, então a comparação é justa, mas o número não é
#   diretamente comparável ao da validação inteira.
# - Sem busca de hiperparâmetros: os valores do LightGBM são escolhas razoáveis, não ajustadas.
# - O treino usa uma amostra das sessões, para caber na memória.
#
# **Próximo passo:** [notebook 05](05_conversao.py), features de conversão por item e de interação sessão × item.
