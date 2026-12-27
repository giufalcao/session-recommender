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
# # OTTO V1: co-visitation matrices as candidate generator
#
# **OTTO series, notebook 2 of 5** · previous: [01 · EDA and baseline](01_eda_baseline.py) · next: [03 · V1.1 ablations](03_ablacoes.py)
#
# > **Corrected version (2026-12-23).** In earlier versions, a bug in the last-30-actions filter left out of the matrices every
# > session with fewer than 30 events. Everything here was recomputed.
#
# **Starting point** ([notebook 01](01_eda_baseline.py)):
# the B2 baseline, using only session history, scores **0.4829** on local validation and is 0.13 points from the history ceiling.
# Reordering history yields nothing more. What is missing are items **outside** the session, especially for:
#
# - sessions with 1 visible event (45% of validation, score 0.35);
# - carts of long sessions (recall drops from 36% to 25%).
#
# **Hypothesis:** items that appear together in the same sessions (co-visitation) are good candidates for someone who saw one of them.
#
# **What this notebook does:**
#
# 1. Computes three co-visitation matrices in **polars on CPU**, in parts, measuring time and memory.
# 2. Measures **candidate recall**, separately from the score: how much a perfect ordering would reach with K candidates.
# 3. Applies ranking rules (history + neighbors + popular) and compares with B2, by type and by session length.
#
# **Reference:** the structure of the matrices follows Chris Deotte's public notebook
# ([Candidate ReRank Model, LB 0.575](https://www.kaggle.com/code/cdeotte/candidate-rerank-model-lb-0-575)),
# reimplemented in polars on CPU. Differences are noted where they appear.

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

# matrix parameters (values from the reference notebook, version 4)
TAIL = 30                         # last actions of each session that enter the pairs
DAY = 24 * 3600
TYPE_WEIGHT = {0: 1.0, 1: 6.0, 2: 3.0}
MATRICES = {
    #  name            window      top-k   weight
    "carts_orders": {"window": DAY,      "topk": 15, "weight": "type"},
    "buy2buy":      {"window": 14 * DAY, "topk": 15, "weight": "one"},
    "clicks":       {"window": DAY,      "topk": 20, "weight": "time"},
}
AID_PARTS = int(os.environ.get("OTTO_AID_PARTS", 12))                    # partitions of aid_x (memory)
PAIRS_PER_CHUNK = int(os.environ.get("OTTO_PAIRS_PER_CHUNK", 300_000_000))  # pair budget per block of sessions

pl.Config.set_tbl_rows(20)
pl.Config.set_thousands_separator(".")
pl.Config.set_decimal_separator(",")
print(f"Python {platform.python_version()} · polars {pl.__version__} · numpy {np.__version__}")
print(f"CPUs: {os.cpu_count()} · total RAM: {psutil.virtual_memory().total / 1e9:.1f} GB · submission: {MAKE_SUBMISSION}")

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
    STEP_LOG.append({"step": name, "seconds": round(dt, 1), "rss_gb": round(rss, 2), "peak_gb": round(peak, 2)})
    print(f"[{name}] {dt:,.1f} s · RSS {rss:,.2f} GB · peak so far {peak:,.2f} GB")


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
# I reuse the Parquet produced by notebook 01, attached as a source of this notebook. If it is not attached,
# I convert the JSON again with the same code (~5 min). The split and metric functions below are **exact copies**
# of those in notebook 01, where they were checked against the organizers' reference implementations.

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
        print(f"{name}: Parquet from notebook 01 at {hits[0]}")
        return pl.read_parquet(hits[0])
    src = sorted(INPUT_DIR.rglob(f"{name}.jsonl"))
    assert src, f"neither otto_{name}.parquet nor {name}.jsonl found in {INPUT_DIR}"
    print(f"{name}: convertendo {src[0]}")
    return jsonl_to_events(src[0])


with step("load data"):
    train = load_events("train")
    test = load_events("test")
print(f"train: {fmt_int(train.height)} events · test: {fmt_int(test.height)} events")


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


with step("time split + labels"):
    local_train, local_val_full, split_ts = temporal_split(train, TEST_DAYS)
    local_val, local_labels, _ = truncate_and_label(local_val_full, SEED)
    del local_val_full
    if not MAKE_SUBMISSION:
        del train, test                       # only the submission uses the full data
    gc.collect()
print(f"local training: {fmt_int(local_train['session'].n_unique())} sessions · "
      f"validation: {fmt_int(local_val['session'].n_unique())} sessions")

# %% [markdown]
# ## 3. Co-visitation matrices
#
# For each session I take the **last 30 actions** and form every pair `(aid_x, aid_y)` with `aid_x ≠ aid_y`
# and time distance smaller than the window. Each pair counts **once per session**, and the weight depends on the matrix:
#
# | Matrix | Events | Window | Pair weight | Top-k kept | Use |
# |---|---|---|---|---|---|
# | `carts_orders` | all | 24 h | type of `aid_y`: click 1, cart 6, order 3 | 15 | carts/orders candidates |
# | `buy2buy` | carts and orders only | 14 days | 1 | 15 | carts/orders candidates from what was already bought |
# | `clicks` | all | 24 h | time of `aid_x`, from 1 (start) to 4 (end of period) | 20 | clicks candidates |
#
# **Deliberate difference from the reference:** there, the `(session, aid_x, aid_y)` duplicate that is kept is the first
# after a sort, which makes the result depend on row order. Here I keep the **largest weight**
# of the pair in the session (a cart beats a click; the more recent pair beats the older one). It is deterministic and has the same intent.
#
# **No leakage:** in validation, the matrices use local training plus the **visible** part of validation sessions,
# just as, on Kaggle, they use `train` plus `test.jsonl`. Labels never enter.
#
# **Memory:** the number of pairs grows with the square of session length. I compute the total number of pairs first,
# split sessions into blocks with a fixed pair budget and split `aid_x` into partitions (remainder of the division),
# accumulating partial sums. Peak memory is bounded by the budget, not by the data size.

# %%
def session_tail(events: pl.DataFrame, only_buys: bool = False) -> pl.DataFrame:
    ev = events.filter(pl.col("type") > 0) if only_buys else events
    # len − position, not len − TAIL: pl.len() is UInt32 and, in sessions with fewer than TAIL events, the subtraction would wrap around
    return ev.filter((pl.len().over("session") - pl.int_range(pl.len()).over("session")) <= TAIL)


_t = pl.DataFrame({"session": [1] * 3 + [2] * TAIL + [3] * (TAIL + 5)}).with_columns(
    pos=pl.int_range(pl.len()).over("session"), type=pl.lit(1))
assert session_tail(_t).group_by("session").agg(n=pl.len(), ini=pl.col("pos").min()).sort("session").rows() == [
    (1, 3, 0), (2, TAIL, 0), (3, TAIL, 5)], "the tail must keep short sessions whole"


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
    print(f"  {name}: {fmt_int(ev.height)} events in the tail · up to {fmt_int(total_pairs)} raw pairs · "
          f"{n_chunks} blocks × {AID_PARTS} partitions")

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
                .group_by("session", "aid", "aid_y").agg(pl.col("w").max())     # one vote per session
                .group_by("aid", "aid_y").agg(pl.col("w").sum())
            )
            acc.append(pairs)
            if len(acc) >= 8:                                                   # compact the partial sums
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
        with step(f"matrix {name} ({tag})"):
            mats[name] = covisitation(events, name)
            mats[name].write_parquet(WORK_DIR / f"covisit_{name}_{tag}.parquet")
        print(f"  → {fmt_int(mats[name]['aid_x'].n_unique())} items with neighbors · {fmt_int(mats[name].height)} rows")
    return mats


# %% [markdown]
# ### 3.1 Is the block version equal to brute force?
#
# Blocks, partitions and partial sums are where a bug would go unnoticed. I compare the result with a naive
# pure-Python implementation, which walks every pair of every session, on 2,000 random sessions, with tiny blocks
# to force many partitions and compactions.

# %%
def covisitation_bruteforce(events: pl.DataFrame, name: str) -> dict[int, list[tuple[int, float]]]:
    cfg = MATRICES[name]
    t0, t1 = events["ts"].min(), events["ts"].max()
    total: dict[tuple[int, int], float] = {}
    for (_,), g in events.group_by("session", maintain_order=True):
        rows = list(zip(g["aid"].to_list(), g["ts"].to_list(), g["type"].to_list()))
        rows = [r for r in rows if r[2] > 0 or not (name == "buy2buy")][-TAIL:]      # tail rebuilt here, without using session_tail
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
        if MATRICES[name]["weight"] != "time":          # integer weights: the order must be identical
            assert g_aids == r_aids, (name, ax)
    print(f"OK: {name} identical to brute force ({fmt_int(len(ref))} items)")
AID_PARTS, PAIRS_PER_CHUNK = saved
del sample, ours, ref, got

# %%
with step("matrices (validation)"):
    val_events = pl.concat([local_train, local_val])
    N_TRAIN_SESS = local_train["session"].n_unique()
    del local_train
    gc.collect()
    mats_val = build_matrices(val_events, "val")
    del val_events
    gc.collect()

# %% [markdown]
# Sanity: do the neighbors make sense? For the most popular validation item, show the first 5 neighbors of each matrix
# and how many times each appears in the visible events (weights are sums, so popular items tend to dominate).

# %%
top_aid = local_val.group_by("aid").len().sort("len", descending=True)["aid"][0]
for name, m in mats_val.items():
    print(f"{name:13s} neighbors of {top_aid}:", m.filter(pl.col("aid_x") == top_aid).head(5)["aid_y"].to_list())

# %% [markdown]
# ## 4. Candidate generator and ranking rules
#
# For each validation session:
#
# - **history**: session items, most recent first;
# - **click neighbors**: neighbors (`clicks` matrix) of all history items, sorted by how many times they appear;
# - **buy neighbors**: neighbors (`carts_orders`) of all history items, plus neighbors (`buy2buy`) of items
#   ordered or added to cart, sorted by how many times they appear;
# - items already in the history are removed from the neighbor lists;
# - **popular**: the most clicked and most ordered of the week (visible events).
#
# Rules, the same as the reference:
#
# - Session with **≥ 20 unique items**: the history already fills the list, so I only reorder the history.
#   Clicks uses recency × type; carts/orders use recency × type + 0.1 per occurrence as a `buy2buy` neighbor.
# - Session with **< 20 unique items**: the whole history, then neighbors, then popular.

# %%
def history_frames(visible: pl.DataFrame) -> pl.DataFrame:
    """Per session: list by recency, number of unique items and weighted scores (long tail)."""
    n = pl.len().over("session")
    pos = pl.int_range(pl.len()).over("session")
    frac = pos / (n - 1).clip(lower_bound=1)
    tw = pl.col("type").replace_strict(TYPE_WEIGHT, return_dtype=pl.Float64)
    ev = visible.with_columns(
        pos=pos,
        w_click=((2.0 ** (0.1 + 0.9 * frac)) - 1.0) * tw,     # logspace(0.1, 1) from the reference
        w_buy=((2.0 ** (0.5 + 0.5 * frac)) - 1.0) * tw,       # logspace(0.5, 1) from the reference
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
    """One row per session with the lists that feed the rules and the recall measurement."""
    per_aid = history_frames(visible)
    hist_src = per_aid.select("session", "aid")
    buy_src = per_aid.filter(pl.col("is_buy")).select("session", "aid")

    nb_click = neighbor_counts(hist_src, mats["clicks"]).join(hist_src, on=["session", "aid"], how="anti")
    nb_buy = (
        pl.concat([neighbor_counts(hist_src, mats["carts_orders"]), neighbor_counts(buy_src, mats["buy2buy"])])
        .group_by("session", "aid").agg(pl.col("cnt").sum(), pl.col("wsum").sum())
        .join(hist_src, on=["session", "aid"], how="anti")
    )

    # long sessions: reorder the history (with buy2buy bonus for purchases)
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
        .join(ranked_list(nb_click, ["cnt", "wsum"], "nb_click", 200), on="session", how="left")   # tie broken by weight
        .join(ranked_list(nb_buy, ["cnt", "wsum"], "nb_buy", 200), on="session", how="left")
        .with_columns(pl.col("nb_click", "nb_buy").fill_null(pl.lit([], dtype=pl.List(pl.Int32))))
    )
    return pools


def candidate_pools_chunked(visible: pl.DataFrame, mats: dict, n_chunks: int = 4) -> pl.DataFrame:
    """Same result as candidate_pools, by blocks of sessions: the joins with the matrices are the memory peak."""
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


with step("candidates (validation)"):
    pop_clicks_val = popular(local_val, 0)
    pop_orders_val = popular(local_val, 2)
    pools_val = candidate_pools_chunked(local_val, mats_val)

# %% [markdown]
# ## 5. Candidate recall
#
# Before any rule, the question is: **is the right item among the candidates?** For each K, I concatenate
# history + neighbors + popular, in that order, cut at K and compute the score with **perfect ordering**
# (hits capped at 20, official denominator). That is the ceiling a ranker could reach with K candidates.
# The "history only" line repeats the ceiling of notebook 01.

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
with step("candidate recall"):
    for k in [20, 50, 100, 200]:
        rows.append({"candidates": "history + popular only", "K": k, **ceiling_at(pools_val, local_labels, k, False)})
        rows.append({"candidates": "history + co-visitation + popular", "K": k, **ceiling_at(pools_val, local_labels, k, True)})
cand = pl.DataFrame(rows).rename({"score": "score ceiling"})
display(cand.with_columns(pl.col(TYPES + ["score ceiling"]).round(4)))

fig, ax = plt.subplots(figsize=(10, 3.8))
for name, style in [("history + popular only", dict(color=VARIANT_COLORS["B2"], ls="--")),
                    ("history + co-visitation + popular", dict(color=VARIANT_COLORS["V1"]))]:
    d = cand.filter(pl.col("candidates") == name)
    ax.plot(d["K"], d["score ceiling"], marker="o", ms=7, label=name, **style)
    ax.text(d["K"][-1] * 1.05, d["score ceiling"][-1], f"{d['score ceiling'][-1]:.3f}", va="center", color=INK)
ax.set_xscale("log")
ax.set_xticks([20, 50, 100, 200], ["20", "50", "100", "200"])
ax.set_xlim(17, 280)
ax.set_xlabel("K candidates per session and type (log scale)")
ax.set_ylabel("score with perfect ordering")
ax.set_title("Candidate recall: ceiling of the weighted score by number of candidates")
ax.legend(loc="lower right")
show("v1_01_recall_candidatos")

# %%
ceil_of = lambda nb, k: cand.filter(pl.col("candidates").str.contains("co-visitation") == nb).filter(pl.col("K") == k)["score ceiling"][0]
display(Markdown(f"""**Reading.** With 20 candidates, co-visitation takes the ceiling from {br(ceil_of(False, 20), 3)} to {br(ceil_of(True, 20), 3)}. The ceiling reaches
**{br(ceil_of(True, 100), 3)} with 100 candidates** and {br(ceil_of(True, 200), 3)} with 200. Without co-visitation, going from 20 to 200 candidates takes the ceiling from
{br(ceil_of(False, 20), 3)} to {br(ceil_of(False, 200), 3)}: history runs out. The distance between the ceiling and the score of the rules (section 6) is the room for a ranker."""))

# %% [markdown]
# ## 6. Ranking rules: V1 against B2

# %%
def b2_preds(pools: pl.DataFrame, pop_clicks: list[int], pop_orders: list[int]) -> pl.DataFrame:
    """B2 of notebook 01 rebuilt from the same lists: recency for clicks, recency × type for purchases."""
    wide = pools.select(
        "session",
        clicks=pl.concat_list("hist", lit_list(pop_clicks)).list.unique(maintain_order=True).list.head(K),
        carts=pl.concat_list("hist_w_click", lit_list(pop_orders)).list.unique(maintain_order=True).list.head(K),
    ).with_columns(orders=pl.col("carts"))
    return wide.unpivot(index="session", variable_name="type", value_name="pred")


with step("V1 + B2 rules"):
    preds_b2 = b2_preds(pools_val, pop_clicks_val, pop_orders_val)
    preds_v1 = apply_rules(pools_val, pop_clicks_val, pop_orders_val)
    res = pl.DataFrame([
        {"variant": "B2 (notebook 01, rebuilt)", **recall_at_k(preds_b2, local_labels)},
        {"variant": "V1 · co-visitation + rules", **recall_at_k(preds_v1, local_labels)},
    ]).rename({"score": "weighted score"})
display(res.with_columns(pl.exclude("variant").round(4)))

# %%
rb, rv = res.row(0, named=True), res.row(1, named=True)
display(Markdown(f"""**Reading.** The rebuilt B2 gives {br(rb['weighted score'])}, against 0.4829 in notebook 01. The small difference comes from carts, which here fills the
list with the popular orders, as in V1. **V1 scores {br(rv['weighted score'])}** ({br(rv['weighted score'] - rb['weighted score'], 4, True)} over B2): clicks
{br(rb['clicks'], 3)} → {br(rv['clicks'], 3)}, carts {br(rb['carts'], 3)} → {br(rv['carts'], 3)} and orders {br(rb['orders'], 3)} → {br(rv['orders'], 3)}. The reference
notebook reports CV 0.5647 with the same rules; the difference to our V1 is {br(rv['weighted score'] - 0.5647, 4, True)}, with another validation draw."""))
if N_TRAIN_SESS > 1_000_000:       # B2 uses no matrices: it has to repeat the known value
    assert abs(rb["weighted score"] - 0.4827) < 5e-4, rb

# %% [markdown]
# ### 6.1 Where the gain shows up: score by length of visible history

# %%
buckets = [("1", 1, 1), ("2–3", 2, 3), ("4–7", 4, 7), ("8–15", 8, 15), ("16+", 16, 10**9)]
vis_len = local_val.group_by("session").agg(n=pl.len())
by_bucket = []
for name, lo, hi in buckets:
    ids = vis_len.filter(pl.col("n").is_between(lo, hi)).select("session")
    lab = local_labels.join(ids, on="session", how="semi")
    for var, p in [("B2", preds_b2), ("V1", preds_v1)]:
        r = recall_at_k(p.join(ids, on="session", how="semi"), lab)
        by_bucket.append({"visible history": name, "sessions": ids.height, "variant": var, **r})
by_bucket = pl.DataFrame(by_bucket)

fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
xs = np.arange(len(buckets))
for ax, t in zip(axes, TYPES):
    for var in ["B2", "V1"]:
        d = by_bucket.filter(pl.col("variant") == var)
        ax.plot(xs, d[t], marker="o", ms=6, color=COLORS[t] if var == "V1" else VARIANT_COLORS["B2"],
                ls="-" if var == "V1" else "--", label=var)
    ax.set_xticks(xs, [b[0] for b in buckets])
    ax.set_title(t)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.set_ylim(0, 1)
    ax.legend(loc="lower right")
axes[0].set_ylabel("Recall@20")
fig.supxlabel("visible events in the validation session", color=INK_2, fontsize=10)
fig.suptitle("V1 (solid) against B2 (dashed), by type and history length", x=0.01, ha="left",
             fontweight="bold", fontsize=12)
plt.tight_layout()
show("v1_02_recall_por_tamanho")
display(by_bucket.pivot(on="variant", index=["visible history", "sessions"], values="score")
        .with_columns(gain=pl.col("V1") - pl.col("B2")).with_columns(pl.col("B2", "V1", "gain").round(4)))

# %%
bk = {(r["visible history"], r["variant"]): r["score"] for r in by_bucket.iter_rows(named=True)}
display(Markdown(f"""**Reading.** With 1 visible event, the score goes from {br(bk['1', 'B2'], 3)} to {br(bk['1', 'V1'], 3)}
({br(bk['1', 'V1'] - bk['1', 'B2'], 3, True)}); with 16 or more, from {br(bk['16+', 'B2'], 3)} to {br(bk['16+', 'V1'], 3)}
({br(bk['16+', 'V1'] - bk['16+', 'B2'], 3, True)}). In long sessions the rule almost only reorders the history."""))

# %% [markdown]
# ## 7. V1 submission on the real test.jsonl
#
# The matrices are recomputed on the full training data + `test.jsonl` (4 weeks + the test week), as on Kaggle.
# It is **off by default** (`OTTO_SUBMISSION=1` turns it on): this study uses only local validation.

# %%
del mats_val, pools_val, preds_b2, preds_v1, local_val, local_labels
_ = gc.collect()

if MAKE_SUBMISSION:
    with step("matrices (submission)"):
        mats_lb = build_matrices(pl.concat([train, test]), "lb")
    with step("V1 submission"):
        pools_lb = candidate_pools_chunked(test, mats_lb)
        sub_preds = apply_rules(pools_lb, popular(test, 0), popular(test, 2))
        submission = sub_preds.select(
            session_type=pl.format("{}_{}", "session", "type"),
            labels=pl.col("pred").cast(pl.List(pl.Utf8)).list.join(" "),
        )
        submission.write_csv(WORK_DIR / "submission.csv")
    assert submission.height == test["session"].n_unique() * 3
    print(f"submission.csv: {fmt_int(submission.height)} rows")

# %% [markdown]
# ## 8. Custo e resultados salvos

# %%
display(pl.DataFrame(STEP_LOG))
print(f"Total time: {sum(s['seconds'] for s in STEP_LOG) / 60:,.1f} min · "
      f"actual peak memory of the process: {max(s['peak_gb'] for s in STEP_LOG):,.1f} GB")

RESULTS.update({
    "versions": {"python": platform.python_version(), "polars": pl.__version__},
    "machine": {"cpus": os.cpu_count(), "ram_gb": round(psutil.virtual_memory().total / 1e9, 1)},
    "params": {"tail": TAIL, "matrices": MATRICES, "aid_parts": AID_PARTS, "pairs_per_chunk": PAIRS_PER_CHUNK},
    "candidate_recall": cand.to_dicts(),
    "results": res.to_dicts(),
    "by_length": by_bucket.to_dicts(),
    "cost": STEP_LOG,
})
_ = (WORK_DIR / "results_v1.json").write_text(json.dumps(RESULTS, indent=2, ensure_ascii=False, default=str))

# %% [markdown]
# ## 9. Conclusions

# %%
cost = {s["step"]: s["seconds"] for s in STEP_LOG}
display(Markdown(f"""
| | |
|---|---|
| Local score | **V1 = {br(rv['weighted score'])}** against B2 = {br(rb['weighted score'])} ({br(rv['weighted score'] - rb['weighted score'], 4, True)}) |
| Candidate ceiling | {' · '.join(f"{br(ceil_of(True, k), 3)} (K = {k})" for k in (20, 50, 100, 200))} |
| Correctness | block matrices equal to an independent brute force, with short sessions included |
| Cost (4 CPUs) | 3 matrices in {cost['matrices (validation)'] / 60:.0f} min; peak memory of {max(s['peak_gb'] for s in STEP_LOG):.0f} GB |
"""))

# %% [markdown]
# **Limitations**
#
# - The matrices use visible events of the evaluated week itself, as in the competition protocol.
# - The local score was not compared with the official score (no submission was made).
#
# **Next step:** [notebook 03](03_ablacoes.py), cheap ablations on the same validation.
