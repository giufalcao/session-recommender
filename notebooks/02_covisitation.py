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
# # OTTO V1: matrizes de co-visitação como gerador de candidatos
#
# **Série OTTO, notebook 2 de 5** · anterior: [01 · EDA e baseline](01_eda_baseline.py) · próximo: [03 · V1.1 ablações](03_ablacoes.py)
#
# > **Versão corrigida (23/12/2026).** Nas versões anteriores, um bug no filtro das últimas 30 ações deixava fora das matrizes toda
# > sessão com menos de 30 eventos. Tudo aqui foi recalculado.
#
# **Ponto de partida** ([notebook 01](01_eda_baseline.py)):
# o baseline B2, só com o histórico da sessão, marca **0,4829** na validação local e fica a 0,13 ponto do teto do histórico.
# Reordenar o histórico não rende mais. O que falta são itens **fora** da sessão, sobretudo para:
#
# - sessões com 1 evento visível (45% da validação, nota 0,35);
# - carts de sessões longas (recall cai de 36% para 25%).
#
# **Hipótese:** itens que aparecem juntos nas mesmas sessões (co-visitação) são bons candidatos para quem viu um deles.
#
# **O que este notebook faz:**
#
# 1. Calcula três matrizes de co-visitação em **polars na CPU**, em partes, medindo tempo e memória.
# 2. Mede o **recall dos candidatos**, separado da nota: quanto uma ordenação perfeita atingiria com K candidatos.
# 3. Aplica regras de ranqueamento (histórico + vizinhos + populares) e compara com o B2, por tipo e por tamanho de sessão.
#
# **Referência:** a estrutura das matrizes segue o notebook público de Chris Deotte
# ([Candidate ReRank Model, LB 0,575](https://www.kaggle.com/code/cdeotte/candidate-rerank-model-lb-0-575)),
# reimplementada em polars na CPU. As diferenças estão anotadas onde aparecem.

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
MAKE_SUBMISSION = os.environ.get("OTTO_SUBMISSION", "0") == "1"

# parâmetros das matrizes (valores do notebook de referência, versão 4)
TAIL = 30                         # últimas ações de cada sessão que entram nos pares
DAY = 24 * 3600
TYPE_WEIGHT = {0: 1.0, 1: 6.0, 2: 3.0}
MATRICES = {
    #  nome            janela      top-k   peso
    "carts_orders": {"window": DAY,      "topk": 15, "weight": "type"},
    "buy2buy":      {"window": 14 * DAY, "topk": 15, "weight": "one"},
    "clicks":       {"window": DAY,      "topk": 20, "weight": "time"},
}
AID_PARTS = int(os.environ.get("OTTO_AID_PARTS", 12))                    # partições de aid_x (memória)
PAIRS_PER_CHUNK = int(os.environ.get("OTTO_PAIRS_PER_CHUNK", 300_000_000))  # orçamento de pares por bloco de sessões

pl.Config.set_tbl_rows(20)
pl.Config.set_thousands_separator(".")
pl.Config.set_decimal_separator(",")
print(f"Python {platform.python_version()} · polars {pl.__version__} · numpy {np.__version__}")
print(f"CPUs: {os.cpu_count()} · RAM total: {psutil.virtual_memory().total / 1e9:.1f} GB · submissão: {MAKE_SUBMISSION}")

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
# ## 2. Dados
#
# Reaproveito o Parquet gerado pelo notebook 01, anexado como fonte deste notebook. Se ele não estiver anexado,
# converto o JSON de novo com o mesmo código (~5 min). As funções de split e de métrica abaixo são **cópias exatas**
# das do notebook 01, onde foram verificadas contra as implementações de referência dos organizadores.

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
    del local_val_full
    if not MAKE_SUBMISSION:
        del train, test                       # só a submissão usa os dados completos
    gc.collect()
print(f"treino local: {fmt_int(local_train['session'].n_unique())} sessões · "
      f"validação: {fmt_int(local_val['session'].n_unique())} sessões")

# %% [markdown]
# ## 3. Matrizes de co-visitação
#
# Para cada sessão, pego as **últimas 30 ações** e formo todos os pares `(aid_x, aid_y)` com `aid_x ≠ aid_y`
# e distância no tempo menor que a janela. Cada par conta **uma vez por sessão**, e o peso depende da matriz:
#
# | Matriz | Eventos | Janela | Peso do par | Top-k guardado | Uso |
# |---|---|---|---|---|---|
# | `carts_orders` | todos | 24 h | tipo de `aid_y`: click 1, cart 6, order 3 | 15 | candidatos de carts/orders |
# | `buy2buy` | só carts e orders | 14 dias | 1 | 15 | candidatos de carts/orders a partir do que já foi comprado |
# | `clicks` | todos | 24 h | tempo de `aid_x`, de 1 (início) a 4 (fim do período) | 20 | candidatos de clicks |
#
# **Diferença deliberada em relação à referência:** lá, a duplicata `(sessão, aid_x, aid_y)` mantida é a primeira
# depois de uma ordenação, o que deixa o resultado dependente da ordem das linhas. Aqui fico com o **maior peso**
# do par na sessão (o cart vence o click; o par mais recente vence o antigo). É determinístico e tem a mesma intenção.
#
# **Sem vazamento:** na validação, as matrizes usam o treino local mais a parte **visível** das sessões de validação,
# assim como, no Kaggle, usam o `train` mais o `test.jsonl`. Os rótulos nunca entram.
#
# **Memória:** o número de pares cresce com o quadrado do tamanho da sessão. Calculo o total de pares antes,
# divido as sessões em blocos com um orçamento fixo de pares e divido `aid_x` em partições (resto da divisão),
# acumulando somas parciais. O pico de memória fica limitado pelo orçamento, não pelo tamanho dos dados.

# %%
def session_tail(events: pl.DataFrame, only_buys: bool = False) -> pl.DataFrame:
    ev = events.filter(pl.col("type") > 0) if only_buys else events
    # len − posição, e não len − TAIL: pl.len() é UInt32 e, em sessões com menos de TAIL eventos, a subtração daria a volta
    return ev.filter((pl.len().over("session") - pl.int_range(pl.len()).over("session")) <= TAIL)


_t = pl.DataFrame({"session": [1] * 3 + [2] * TAIL + [3] * (TAIL + 5)}).with_columns(
    pos=pl.int_range(pl.len()).over("session"), type=pl.lit(1))
assert session_tail(_t).group_by("session").agg(n=pl.len(), ini=pl.col("pos").min()).sort("session").rows() == [
    (1, 3, 0), (2, TAIL, 0), (3, TAIL, 5)], "a cauda tem de manter sessões curtas inteiras"


def pair_weight(kind: str, t0: int, t1: int) -> pl.Expr:
    if kind == "type":
        return pl.col("type_y").replace_strict(TYPE_WEIGHT, return_dtype=pl.Float32)
    if kind == "time":
        return (1 + 3 * (pl.col("ts") - t0) / (t1 - t0)).cast(pl.Float32)
    return pl.lit(1.0, dtype=pl.Float32)


def covisitation(events: pl.DataFrame, name: str) -> pl.DataFrame:
    cfg = MATRICES[name]
    ev = session_tail(events, only_buys=(name == "buy2buy")).select("session", "aid", "ts", "type")
    t0, t1 = events["ts"].min(), events["ts"].max()

    sizes = ev.group_by("session").len().sort("session").with_columns(
        chunk=(pl.col("len").cast(pl.Int64).pow(2).cum_sum() // PAIRS_PER_CHUNK).cast(pl.Int32)
    )
    total_pairs = int(sizes.select(pl.col("len").cast(pl.Int64).pow(2).sum()).item())
    ev = ev.join(sizes.select("session", "chunk"), on="session")
    n_chunks = int(sizes["chunk"].max()) + 1
    print(f"  {name}: {fmt_int(ev.height)} eventos na cauda · até {fmt_int(total_pairs)} pares brutos · "
          f"{n_chunks} blocos × {AID_PARTS} partições")

    w = pair_weight(cfg["weight"], t0, t1)
    tops = []
    for part in range(AID_PARTS):
        acc = []
        for c in range(n_chunks):
            block = ev.filter(pl.col("chunk") == c).drop("chunk")
            left = block.filter(pl.col("aid") % AID_PARTS == part)
            pairs = (
                left.join(block, on="session", suffix="_y")
                .filter((pl.col("aid") != pl.col("aid_y")) & ((pl.col("ts") - pl.col("ts_y")).abs() < cfg["window"]))
                .with_columns(w=w)
                .group_by("session", "aid", "aid_y").agg(pl.col("w").max())     # um voto por sessão
                .group_by("aid", "aid_y").agg(pl.col("w").sum())
            )
            acc.append(pairs)
            if len(acc) >= 8:                                                   # compacta as somas parciais
                acc = [pl.concat(acc).group_by("aid", "aid_y").agg(pl.col("w").sum())]
        part_df = pl.concat(acc).group_by("aid", "aid_y").agg(pl.col("w").sum())
        tops.append(
            part_df.sort(["aid", "w", "aid_y"], descending=[False, True, False])
            .group_by("aid", maintain_order=True).head(cfg["topk"])
        )
        del acc, part_df
        gc.collect()
    out = pl.concat(tops).rename({"aid": "aid_x"})
    return out.with_columns(rank=pl.int_range(pl.len(), dtype=pl.Int16).over("aid_x"))


def build_matrices(events: pl.DataFrame, tag: str) -> dict[str, pl.DataFrame]:
    mats = {}
    for name in MATRICES:
        with step(f"matriz {name} ({tag})"):
            mats[name] = covisitation(events, name)
            mats[name].write_parquet(WORK_DIR / f"covisit_{name}_{tag}.parquet")
        print(f"  → {fmt_int(mats[name]['aid_x'].n_unique())} itens com vizinhos · {fmt_int(mats[name].height)} linhas")
    return mats


# %% [markdown]
# ### 3.1 A versão em blocos é igual à força bruta?
#
# Blocos, partições e somas parciais são onde um bug passaria despercebido. Comparo o resultado com uma implementação
# ingênua em Python puro, que percorre todos os pares de cada sessão, em 2.000 sessões sorteadas, com blocos minúsculos
# para forçar muitas partições e compactações.

# %%
def covisitation_bruteforce(events: pl.DataFrame, name: str) -> dict[int, list[tuple[int, float]]]:
    cfg = MATRICES[name]
    t0, t1 = events["ts"].min(), events["ts"].max()
    total: dict[tuple[int, int], float] = {}
    for (_,), g in events.group_by("session", maintain_order=True):
        rows = list(zip(g["aid"].to_list(), g["ts"].to_list(), g["type"].to_list()))
        rows = [r for r in rows if r[2] > 0 or not (name == "buy2buy")][-TAIL:]      # cauda refeita aqui, sem usar session_tail
        best: dict[tuple[int, int], float] = {}
        for ax, tx, _ in rows:
            for ay, ty, kind_y in rows:
                if ax == ay or abs(tx - ty) >= cfg["window"]:
                    continue
                w = {"type": TYPE_WEIGHT[kind_y], "time": 1 + 3 * (tx - t0) / (t1 - t0), "one": 1.0}[cfg["weight"]]
                best[(ax, ay)] = max(best.get((ax, ay), 0.0), w)
        for key, w in best.items():
            total[key] = total.get(key, 0.0) + w
    by_x: dict[int, list[tuple[int, float]]] = {}
    for (ax, ay), w in total.items():
        by_x.setdefault(ax, []).append((ay, w))
    return {ax: sorted(v, key=lambda p: (-p[1], p[0]))[: cfg["topk"]] for ax, v in by_x.items()}


rng = np.random.default_rng(7)
sample_ids = rng.choice(local_train["session"].unique().to_numpy(), size=2000, replace=False)
sample = local_train.filter(pl.col("session").is_in(sample_ids))
saved = (AID_PARTS, PAIRS_PER_CHUNK)
AID_PARTS, PAIRS_PER_CHUNK = 3, 5_000
for name in MATRICES:
    ours = covisitation(sample, name)
    ref = covisitation_bruteforce(sample, name)
    got = {ax: list(zip(g["aid_y"].to_list(), g["w"].to_list())) for (ax,), g in ours.group_by("aid_x")}
    assert got.keys() == ref.keys(), name
    for ax, pairs in ref.items():
        g_aids, g_w = zip(*got[ax])
        r_aids, r_w = zip(*pairs)
        assert np.allclose(g_w, r_w, rtol=1e-4), (name, ax)
        if MATRICES[name]["weight"] != "time":          # pesos inteiros: a ordem tem de ser idêntica
            assert g_aids == r_aids, (name, ax)
    print(f"OK: {name} idêntica à força bruta ({fmt_int(len(ref))} itens)")
AID_PARTS, PAIRS_PER_CHUNK = saved
del sample, ours, ref, got

# %%
with step("matrizes (validação)"):
    val_events = pl.concat([local_train, local_val])
    N_TRAIN_SESS = local_train["session"].n_unique()
    del local_train
    gc.collect()
    mats_val = build_matrices(val_events, "val")
    del val_events
    gc.collect()

# %% [markdown]
# Sanidade: os vizinhos fazem sentido? Para o item mais popular da validação, mostro os 5 primeiros vizinhos de cada matriz
# e quantas vezes cada um aparece nos eventos visíveis (os pesos são somas, então itens populares tendem a dominar).

# %%
top_aid = local_val.group_by("aid").len().sort("len", descending=True)["aid"][0]
for name, m in mats_val.items():
    print(f"{name:13s} vizinhos de {top_aid}:", m.filter(pl.col("aid_x") == top_aid).head(5)["aid_y"].to_list())

# %% [markdown]
# ## 4. Gerador de candidatos e regras de ranqueamento
#
# Para cada sessão de validação:
#
# - **histórico**: itens da sessão, do mais recente ao mais antigo;
# - **vizinhos de clicks**: vizinhos (matriz `clicks`) de todos os itens do histórico, ordenados por quantas vezes aparecem;
# - **vizinhos de compra**: vizinhos (`carts_orders`) de todos os itens do histórico, mais vizinhos (`buy2buy`) dos itens
#   comprados ou postos no carrinho, ordenados por quantas vezes aparecem;
# - itens já no histórico saem das listas de vizinhos;
# - **populares**: os mais clicados e os mais pedidos da semana (eventos visíveis).
#
# Regras, iguais às da referência:
#
# - Sessão com **≥ 20 itens únicos**: o histórico já preenche a lista, então só reordeno o histórico.
#   Clicks usa recência × tipo; carts/orders usam recência × tipo + 0,1 por ocorrência como vizinho `buy2buy`.
# - Sessão com **< 20 itens únicos**: histórico inteiro, depois vizinhos, depois populares.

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
    """Uma linha por sessão com as listas que alimentam as regras e a medição de recall."""
    per_aid = history_frames(visible)
    hist_src = per_aid.select("session", "aid")
    buy_src = per_aid.filter(pl.col("is_buy")).select("session", "aid")

    nb_click = neighbor_counts(hist_src, mats["clicks"]).join(hist_src, on=["session", "aid"], how="anti")
    nb_buy = (
        pl.concat([neighbor_counts(hist_src, mats["carts_orders"]), neighbor_counts(buy_src, mats["buy2buy"])])
        .group_by("session", "aid").agg(pl.col("cnt").sum(), pl.col("wsum").sum())
        .join(hist_src, on=["session", "aid"], how="anti")
    )

    # sessões longas: reordenação do histórico (com bônus buy2buy para compras)
    b2b_bonus = neighbor_counts(buy_src, mats["buy2buy"]).select("session", "aid", bonus=pl.col("cnt") * 0.1)
    long_buy = (
        pl.concat([per_aid.select("session", "aid", s=pl.col("w_buy")),
                   b2b_bonus.select("session", "aid", s=pl.col("bonus"))])
        .group_by("session", "aid").agg(pl.col("s").sum())
    )

    pools = (
        per_aid.group_by("session").agg(n_unique=pl.len())
        .join(ranked_list(per_aid, "last", "hist"), on="session")
        .join(ranked_list(per_aid, "w_click", "hist_w_click", K), on="session")
        .join(ranked_list(long_buy, "s", "hist_w_buy", K), on="session")
        .join(ranked_list(nb_click, ["cnt", "wsum"], "nb_click", 200), on="session", how="left")   # desempate pelo peso
        .join(ranked_list(nb_buy, ["cnt", "wsum"], "nb_buy", 200), on="session", how="left")
        .with_columns(pl.col("nb_click", "nb_buy").fill_null(pl.lit([], dtype=pl.List(pl.Int32))))
    )
    return pools


def candidate_pools_chunked(visible: pl.DataFrame, mats: dict, n_chunks: int = 4) -> pl.DataFrame:
    """Mesmo resultado de candidate_pools, por blocos de sessões: as junções com as matrizes são o pico de memória."""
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


with step("candidatos (validação)"):
    pop_clicks_val = popular(local_val, 0)
    pop_orders_val = popular(local_val, 2)
    pools_val = candidate_pools_chunked(local_val, mats_val)

# %% [markdown]
# ## 5. Recall dos candidatos
#
# Antes de qualquer regra, a pergunta é: **o item certo está entre os candidatos?** Para cada K, junto
# histórico + vizinhos + populares, nessa ordem, corto em K e calculo a nota com a **ordenação perfeita**
# (acertos limitados a 20, denominador oficial). Esse é o teto que um ranker conseguiria com K candidatos.
# A linha "só histórico" repete o teto do notebook 01.

# %%
def pool_expr(kind: str, include_nb: bool, pop: list[int]) -> pl.Expr:
    nb = "nb_click" if kind == "clicks" else "nb_buy"
    parts = ["hist", nb] if include_nb else ["hist"]
    return pl.concat_list(*parts, lit_list(pop)).list.unique(maintain_order=True)


def ceiling_at(pools: pl.DataFrame, labels: pl.DataFrame, k: int, include_nb: bool) -> dict:
    wide = pools.select(
        "session",
        clicks=pool_expr("clicks", include_nb, pop_clicks_val).list.head(k),
        carts=pool_expr("buys", include_nb, pop_orders_val).list.head(k),
        orders=pool_expr("buys", include_nb, pop_orders_val).list.head(k),
    )
    preds = wide.unpivot(index="session", variable_name="type", value_name="pred")
    return recall_at_k(preds, labels, k=k, truncate=False)


rows = []
with step("recall dos candidatos"):
    for k in [20, 50, 100, 200]:
        rows.append({"candidatos": "só histórico + populares", "K": k, **ceiling_at(pools_val, local_labels, k, False)})
        rows.append({"candidatos": "histórico + co-visitação + populares", "K": k, **ceiling_at(pools_val, local_labels, k, True)})
cand = pl.DataFrame(rows).rename({"score": "teto da nota"})
display(cand.with_columns(pl.col(TYPES + ["teto da nota"]).round(4)))

fig, ax = plt.subplots(figsize=(10, 3.8))
for name, style in [("só histórico + populares", dict(color=VARIANT_COLORS["B2"], ls="--")),
                    ("histórico + co-visitação + populares", dict(color=VARIANT_COLORS["V1"]))]:
    d = cand.filter(pl.col("candidatos") == name)
    ax.plot(d["K"], d["teto da nota"], marker="o", ms=7, label=name, **style)
    ax.text(d["K"][-1] * 1.05, d["teto da nota"][-1], f"{d['teto da nota'][-1]:.3f}", va="center", color=INK)
ax.set_xscale("log")
ax.set_xticks([20, 50, 100, 200], ["20", "50", "100", "200"])
ax.set_xlim(17, 280)
ax.set_xlabel("K candidatos por sessão e tipo (escala log)")
ax.set_ylabel("nota com ordenação perfeita")
ax.set_title("Recall dos candidatos: teto da nota ponderada por número de candidatos")
ax.legend(loc="lower right")
show("v1_01_recall_candidatos")

# %%
ceil_of = lambda nb, k: cand.filter(pl.col("candidatos").str.contains("co-visitação") == nb).filter(pl.col("K") == k)["teto da nota"][0]
display(Markdown(f"""**Leitura.** Com 20 candidatos, a co-visitação leva o teto de {br(ceil_of(False, 20), 3)} para {br(ceil_of(True, 20), 3)}. O teto chega a
**{br(ceil_of(True, 100), 3)} com 100 candidatos** e {br(ceil_of(True, 200), 3)} com 200. Sem co-visitação, passar de 20 para 200 candidatos leva o teto de
{br(ceil_of(False, 20), 3)} para {br(ceil_of(False, 200), 3)}: o histórico acaba. A distância entre o teto e a nota das regras (seção 6) é o espaço de um ranker."""))

# %% [markdown]
# ## 6. Regras de ranqueamento: V1 contra B2

# %%
def b2_preds(pools: pl.DataFrame, pop_clicks: list[int], pop_orders: list[int]) -> pl.DataFrame:
    """B2 do notebook 01 reconstruído a partir das mesmas listas: recência para clicks, recência × tipo para compras."""
    wide = pools.select(
        "session",
        clicks=pl.concat_list("hist", lit_list(pop_clicks)).list.unique(maintain_order=True).list.head(K),
        carts=pl.concat_list("hist_w_click", lit_list(pop_orders)).list.unique(maintain_order=True).list.head(K),
    ).with_columns(orders=pl.col("carts"))
    return wide.unpivot(index="session", variable_name="type", value_name="pred")


with step("regras V1 + B2"):
    preds_b2 = b2_preds(pools_val, pop_clicks_val, pop_orders_val)
    preds_v1 = apply_rules(pools_val, pop_clicks_val, pop_orders_val)
    res = pl.DataFrame([
        {"variante": "B2 (notebook 01, reconstruído)", **recall_at_k(preds_b2, local_labels)},
        {"variante": "V1 · co-visitação + regras", **recall_at_k(preds_v1, local_labels)},
    ]).rename({"score": "nota ponderada"})
display(res.with_columns(pl.exclude("variante").round(4)))

# %%
rb, rv = res.row(0, named=True), res.row(1, named=True)
display(Markdown(f"""**Leitura.** O B2 reconstruído dá {br(rb['nota ponderada'])}, contra 0,4829 no notebook 01. A pequena diferença vem de carts, que aqui completa a
lista com os populares de orders, como no V1. O **V1 marca {br(rv['nota ponderada'])}** ({br(rv['nota ponderada'] - rb['nota ponderada'], 4, True)} sobre o B2): clicks
{br(rb['clicks'], 3)} → {br(rv['clicks'], 3)}, carts {br(rb['carts'], 3)} → {br(rv['carts'], 3)} e orders {br(rb['orders'], 3)} → {br(rv['orders'], 3)}. O notebook de
referência relata CV 0,5647 com as mesmas regras; a diferença para o nosso V1 é de {br(rv['nota ponderada'] - 0.5647, 4, True)}, com outro sorteio de validação."""))
if N_TRAIN_SESS > 1_000_000:       # o B2 não usa matrizes: tem de repetir o valor já conhecido
    assert abs(rb["nota ponderada"] - 0.4827) < 5e-4, rb

# %% [markdown]
# ### 6.1 Onde o ganho aparece: nota por tamanho do histórico visível

# %%
buckets = [("1", 1, 1), ("2–3", 2, 3), ("4–7", 4, 7), ("8–15", 8, 15), ("16+", 16, 10**9)]
vis_len = local_val.group_by("session").agg(n=pl.len())
by_bucket = []
for name, lo, hi in buckets:
    ids = vis_len.filter(pl.col("n").is_between(lo, hi)).select("session")
    lab = local_labels.join(ids, on="session", how="semi")
    for var, p in [("B2", preds_b2), ("V1", preds_v1)]:
        r = recall_at_k(p.join(ids, on="session", how="semi"), lab)
        by_bucket.append({"histórico visível": name, "sessões": ids.height, "variante": var, **r})
by_bucket = pl.DataFrame(by_bucket)

fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
xs = np.arange(len(buckets))
for ax, t in zip(axes, TYPES):
    for var in ["B2", "V1"]:
        d = by_bucket.filter(pl.col("variante") == var)
        ax.plot(xs, d[t], marker="o", ms=6, color=COLORS[t] if var == "V1" else VARIANT_COLORS["B2"],
                ls="-" if var == "V1" else "--", label=var)
    ax.set_xticks(xs, [b[0] for b in buckets])
    ax.set_title(t)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.set_ylim(0, 1)
    ax.legend(loc="lower right")
axes[0].set_ylabel("Recall@20")
fig.supxlabel("eventos visíveis na sessão de validação", color=INK_2, fontsize=10)
fig.suptitle("V1 (cheio) contra B2 (tracejado), por tipo e tamanho do histórico", x=0.01, ha="left",
             fontweight="bold", fontsize=12)
plt.tight_layout()
show("v1_02_recall_por_tamanho")
display(by_bucket.pivot(on="variante", index=["histórico visível", "sessões"], values="score")
        .with_columns(ganho=pl.col("V1") - pl.col("B2")).with_columns(pl.col("B2", "V1", "ganho").round(4)))

# %%
bk = {(r["histórico visível"], r["variante"]): r["score"] for r in by_bucket.iter_rows(named=True)}
display(Markdown(f"""**Leitura.** Com 1 evento visível, a nota vai de {br(bk['1', 'B2'], 3)} a {br(bk['1', 'V1'], 3)}
({br(bk['1', 'V1'] - bk['1', 'B2'], 3, True)}); com 16 ou mais, de {br(bk['16+', 'B2'], 3)} a {br(bk['16+', 'V1'], 3)}
({br(bk['16+', 'V1'] - bk['16+', 'B2'], 3, True)}). Nas sessões longas a regra quase só reordena o histórico."""))

# %% [markdown]
# ## 7. Submissão V1 sobre o test.jsonl real
#
# As matrizes são recalculadas sobre o treino completo + `test.jsonl` (4 semanas + a semana de teste), como no Kaggle.
# Fica **desligado por padrão** (`OTTO_SUBMISSION=1` liga): este estudo usa só a validação local.

# %%
del mats_val, pools_val, preds_b2, preds_v1, local_val, local_labels
_ = gc.collect()

if MAKE_SUBMISSION:
    with step("matrizes (submissão)"):
        mats_lb = build_matrices(pl.concat([train, test]), "lb")
    with step("submissão V1"):
        pools_lb = candidate_pools_chunked(test, mats_lb)
        sub_preds = apply_rules(pools_lb, popular(test, 0), popular(test, 2))
        submission = sub_preds.select(
            session_type=pl.format("{}_{}", "session", "type"),
            labels=pl.col("pred").cast(pl.List(pl.Utf8)).list.join(" "),
        )
        submission.write_csv(WORK_DIR / "submission.csv")
    assert submission.height == test["session"].n_unique() * 3
    print(f"submission.csv: {fmt_int(submission.height)} linhas")

# %% [markdown]
# ## 8. Custo e resultados salvos

# %%
display(pl.DataFrame(STEP_LOG))
print(f"Tempo total: {sum(s['segundos'] for s in STEP_LOG) / 60:,.1f} min · "
      f"pico real de memória do processo: {max(s['pico_gb'] for s in STEP_LOG):,.1f} GB")

RESULTS.update({
    "versoes": {"python": platform.python_version(), "polars": pl.__version__},
    "maquina": {"cpus": os.cpu_count(), "ram_gb": round(psutil.virtual_memory().total / 1e9, 1)},
    "params": {"tail": TAIL, "matrices": MATRICES, "aid_parts": AID_PARTS, "pairs_per_chunk": PAIRS_PER_CHUNK},
    "recall_candidatos": cand.to_dicts(),
    "resultados": res.to_dicts(),
    "por_tamanho": by_bucket.to_dicts(),
    "custo": STEP_LOG,
})
_ = (WORK_DIR / "results_v1.json").write_text(json.dumps(RESULTS, indent=2, ensure_ascii=False, default=str))

# %% [markdown]
# ## 9. Conclusões

# %%
cost = {s["etapa"]: s["segundos"] for s in STEP_LOG}
display(Markdown(f"""
| | |
|---|---|
| Nota local | **V1 = {br(rv['nota ponderada'])}** contra B2 = {br(rb['nota ponderada'])} ({br(rv['nota ponderada'] - rb['nota ponderada'], 4, True)}) |
| Teto dos candidatos | {' · '.join(f"{br(ceil_of(True, k), 3)} (K = {k})" for k in (20, 50, 100, 200))} |
| Correção | matrizes em blocos iguais a uma força bruta independente, com sessões curtas incluídas |
| Custo (4 CPUs) | 3 matrizes em {cost['matrizes (validação)'] / 60:.0f} min; pico de memória de {max(s['pico_gb'] for s in STEP_LOG):.0f} GB |
"""))

# %% [markdown]
# **Limitações**
#
# - As matrizes usam eventos visíveis da própria semana avaliada, como no protocolo da competição.
# - A nota local não foi comparada com a nota oficial (nenhuma submissão foi feita).
#
# **Próximo passo:** [notebook 03](03_ablacoes.py), ablações baratas sobre a mesma validação.
