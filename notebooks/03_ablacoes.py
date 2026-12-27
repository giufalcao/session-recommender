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
# # OTTO V1.1: co-visitation ablations
#
# **OTTO series, notebook 3 of 5** · previous: [02 · V1 co-visitation](02_covisitation.py) · next: [04 · V2 ranker](04_ranker.py)
#
# > **Corrected version (2026-12-23).** In earlier versions, a bug in the last-30-actions filter left out of the matrices every
# > session with fewer than 30 events. Everything here was recomputed.
#
# **Starting point** ([notebook 02](02_covisitation.py)): three co-visitation
# matrices + rules (V1), rebuilt here as the reference. Chris Deotte's notebook reports CV 0.5647 with the same
# rules, and a rules-only model with 20 matrices reaches LB 0.590. This notebook tests, one at a time, cheap
# changes in that direction.
#
# | Variant | What changes from V1 | Hypothesis |
# |---|---|---|
# | **A1 · duplicates as in the reference** | in `carts_orders`, the pair that counts in the session is the most recent one, not the one with the largest weight | the reference criterion may yield more than ours |
# | **A2 · top 40 neighbors** | the three matrices keep 40 neighbors instead of 15/15/20 | more neighbors give more votes and more candidates to short sessions |
# | **A3 · 1 h decay on clicks** | pair weight = ½ to the power of (hours between the events), instead of a linear weight in time | the next click depends on what came right before |
# | **A4 · + buy-forward matrix** | new source of votes for carts/orders: pairs forward in time only, `aid_y` bought, 1 h decay | captures "viewed X, then bought Y" without mixing up the order |
#
# **Decision rule, written before the results:** a change is adopted if the 95% interval of its gain over V1
# (paired bootstrap by session) lies entirely above zero. Adopted changes are combined into a final variant.
#
# **Scope:** local validation only, no submission. The data, metric, history and rule functions are exact copies of
# those in notebook 02.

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

TAIL = 30
DAY = 24 * 3600
HOUR = 3600
TYPE_WEIGHT = {0: 1.0, 1: 6.0, 2: 3.0}
TOPK_MAX = 40                     # everything is computed with 40 neighbors; V1 uses the first 15/15/20
V1_TOPK = {"carts_orders": 15, "buy2buy": 15, "clicks": 20, "buy_forward": 20}
MATRICES = {
    #  name                  window  weight    buys only    aid_y bought    forward only    duplicates
    "carts_orders":        dict(window=DAY,      weight="type",  buys=False, y_buys=False, forward=False, dedup="max"),
    "buy2buy":             dict(window=14 * DAY, weight="one",   buys=True,  y_buys=False, forward=False, dedup="max"),
    "clicks":              dict(window=DAY,      weight="time",  buys=False, y_buys=False, forward=False, dedup="max"),
    "carts_orders_latest": dict(window=DAY,      weight="type",  buys=False, y_buys=False, forward=False, dedup="latest"),
    "clicks_decay":        dict(window=DAY,      weight="decay", buys=False, y_buys=False, forward=False, dedup="max"),
    "buy_forward":         dict(window=DAY,      weight="decay", buys=False, y_buys=True,  forward=True,  dedup="max"),
}
AID_PARTS = int(os.environ.get("OTTO_AID_PARTS", 12))
PAIRS_PER_CHUNK = int(os.environ.get("OTTO_PAIRS_PER_CHUNK", 300_000_000))
N_BOOT = int(os.environ.get("OTTO_N_BOOT", 200))

pl.Config.set_tbl_rows(20)
pl.Config.set_thousands_separator(".")
pl.Config.set_decimal_separator(",")
print(f"Python {platform.python_version()} · polars {pl.__version__} · numpy {np.__version__}")
print(f"CPUs: {os.cpu_count()} · total RAM: {psutil.virtual_memory().total / 1e9:.1f} GB")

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
# ## 2. Data and validation (same as notebook 02)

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
    del local_val_full, train, test
    gc.collect()
print(f"local training: {fmt_int(local_train['session'].n_unique())} sessions · "
      f"validation: {fmt_int(local_val['session'].n_unique())} sessions")
REAL_DATA = local_val["session"].n_unique() > 1_000_000

# %% [markdown]
# ## 3. Matrices, now parameterized
#
# The function is that of notebook 02 with four more options, each used by one variant:
#
# - `y_buys`: only pairs whose `aid_y` is a cart or an order (A4);
# - `forward`: only pairs with `aid_y` after `aid_x` in time (A4);
# - `decay` weight: ½ to the power of (hours between the two events) (A3, A4);
# - `dedup="latest"`: within the session, the pair with the most recent `aid_x`, then the most recent `aid_y`, counts (A1). It is what the
#   reference's `drop_duplicates` does after sorting the session from the newest event to the oldest, in pandas.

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
    if kind == "decay":
        return (0.5 ** ((pl.col("ts") - pl.col("ts_y")).abs() / HOUR)).cast(pl.Float32)
    return pl.lit(1.0, dtype=pl.Float32)


def covisitation(events: pl.DataFrame, name: str, topk: int = TOPK_MAX) -> pl.DataFrame:
    cfg = MATRICES[name]
    ev = session_tail(events, only_buys=cfg["buys"]).select("session", "aid", "ts", "type")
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
    cond = (pl.col("aid") != pl.col("aid_y")) & ((pl.col("ts") - pl.col("ts_y")).abs() < cfg["window"])
    if cfg["forward"]:
        cond = cond & (pl.col("ts_y") > pl.col("ts"))
    if cfg["dedup"] == "latest":
        vote = pl.col("w").sort_by(["ts", "ts_y", "w"], descending=[True, True, True]).first()
    else:
        vote = pl.col("w").max()

    tops = []
    for part in range(AID_PARTS):
        acc = []
        for c in range(n_chunks):
            block = ev.filter(pl.col("chunk") == c).drop("chunk")
            left = block.filter(pl.col("aid") % AID_PARTS == part)
            right = block.filter(pl.col("type") > 0) if cfg["y_buys"] else block
            pairs = (
                left.join(right, on="session", suffix="_y")
                .filter(cond)
                .with_columns(w=w)
                .group_by("session", "aid", "aid_y").agg(vote)                 # one vote per session
                .group_by("aid", "aid_y").agg(pl.col("w").sum())
            )
            acc.append(pairs)
            if len(acc) >= 8:
                acc = [pl.concat(acc).group_by("aid", "aid_y").agg(pl.col("w").sum())]
        part_df = pl.concat(acc).group_by("aid", "aid_y").agg(pl.col("w").sum())
        tops.append(
            part_df.sort(["aid", "w", "aid_y"], descending=[False, True, False])
            .group_by("aid", maintain_order=True).head(topk)
        )
        del acc, part_df
        gc.collect()
    out = pl.concat(tops).rename({"aid": "aid_x"})
    return out.with_columns(rank=pl.int_range(pl.len(), dtype=pl.Int16).over("aid_x"))


def covisitation_bruteforce(events: pl.DataFrame, name: str, topk: int = TOPK_MAX) -> dict[int, list[tuple[int, float]]]:
    cfg = MATRICES[name]
    t0, t1 = events["ts"].min(), events["ts"].max()
    total: dict[tuple[int, int], float] = {}
    for (_,), g in events.group_by("session", maintain_order=True):
        rows = list(zip(g["aid"].to_list(), g["ts"].to_list(), g["type"].to_list()))
        rows = [r for r in rows if r[2] > 0 or not cfg["buys"]][-TAIL:]      # tail rebuilt here, without using session_tail
        best: dict[tuple[int, int], tuple] = {}
        for ax, tx, _ in rows:
            for ay, ty, kind_y in rows:
                if ax == ay or abs(tx - ty) >= cfg["window"]:
                    continue
                if cfg["y_buys"] and kind_y == 0:
                    continue
                if cfg["forward"] and not ty > tx:
                    continue
                w = {"type": TYPE_WEIGHT[kind_y], "time": 1 + 3 * (tx - t0) / (t1 - t0), "one": 1.0,
                     "decay": 0.5 ** (abs(tx - ty) / HOUR)}[cfg["weight"]]
                key = (w,) if cfg["dedup"] == "max" else (tx, ty, w)
                if (ax, ay) not in best or key > best[(ax, ay)][0]:
                    best[(ax, ay)] = (key, w)
        for pair, (_, w) in best.items():
            total[pair] = total.get(pair, 0.0) + w
    by_x: dict[int, list[tuple[int, float]]] = {}
    for (ax, ay), w in total.items():
        by_x.setdefault(ax, []).append((ay, w))
    return {ax: sorted(v, key=lambda p: (-p[1], p[0]))[:topk] for ax, v in by_x.items()}


# %% [markdown]
# ### 3.1 Does each new configuration match brute force?
#
# Same test as notebook 02, now for the six configurations: 2,000 random sessions, tiny blocks.
# Integer weights require the same order; continuous weights (time, decay) require the same weights, with tolerance.

# %%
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
        assert np.allclose(g_w, r_w, rtol=1e-4, atol=1e-6), (name, ax)
        if MATRICES[name]["weight"] in ("type", "one"):
            assert g_aids == r_aids, (name, ax)
    print(f"OK: {name} equal to brute force ({fmt_int(len(ref))} items)")
AID_PARTS, PAIRS_PER_CHUNK = saved
del sample, ours, ref, got

# %%
MAT_COST = {}
with step("matrices (validation)"):
    val_events = pl.concat([local_train, local_val])
    del local_train
    for name in MATRICES:
        t = time.perf_counter()
        with step(f"matrix {name}"):
            covisitation(val_events, name).write_parquet(WORK_DIR / f"covisit_{name}.parquet")
        MAT_COST[name] = round(time.perf_counter() - t, 1)
        gc.collect()
    del val_events
    gc.collect()


def load_matrix(name: str, topk: int) -> pl.DataFrame:
    return pl.read_parquet(WORK_DIR / f"covisit_{name}.parquet").filter(pl.col("rank") < topk)


# %% [markdown]
# ## 4. Candidates and rules (same as notebook 02, with an optional source)
#
# The only change: if there is a `buy_forward` matrix (A4), its neighbors enter as extra votes in the buy
# list, added to those of `carts_orders` and `buy2buy`.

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



def pool_expr(kind: str, pop: list[int]) -> pl.Expr:
    nb = "nb_click" if kind == "clicks" else "nb_buy"
    return pl.concat_list("hist", nb, lit_list(pop)).list.unique(maintain_order=True)


def ceiling_at(pools: pl.DataFrame, labels: pl.DataFrame, k: int) -> float:
    wide = pools.select(
        "session",
        clicks=pool_expr("clicks", pop_clicks_val).list.head(k),
        carts=pool_expr("buys", pop_orders_val).list.head(k),
        orders=pool_expr("buys", pop_orders_val).list.head(k),
    )
    preds = wide.unpivot(index="session", variable_name="type", value_name="pred")
    return recall_at_k(preds, labels, k=k, truncate=False)["score"]


# %% [markdown]
# ## 5. Paired evaluation
#
# All variants are evaluated on the **same** sessions and labels. For each one I keep the hits per label
# row, which allows a **paired** bootstrap: I resample sessions with replacement (Poisson weights), recompute the score
# of V1 and of the variant on the same sample and take the 95% interval of the difference. That way the noise of the
# validation sample, common to both variants, does not enter the interval.

# %%
base = (
    local_labels.select("session", "type", denom=pl.col("gt").list.len().clip(upper_bound=K))
    .sort("session", "type").with_row_index("row")
)
type_idx = base["type"].replace_strict({t: i for i, t in enumerate(TYPES)}, return_dtype=pl.Int8).to_numpy()
sess_idx = base["session"].rank("dense").cast(pl.Int64).to_numpy() - 1
denom = base["denom"].to_numpy().astype(np.float64)
TYPE_W = np.array([WEIGHTS[t] for t in TYPES])

buckets = [("1", 1, 1), ("2–3", 2, 3), ("4–7", 4, 7), ("8–15", 8, 15), ("16+", 16, 10**9)]
vis_len = local_val.group_by("session").agg(n=pl.len())
bucket_of = base.join(vis_len, on="session", how="left").sort("row").select(
    b=pl.when(pl.col("n") <= 1).then(0).when(pl.col("n") <= 3).then(1).when(pl.col("n") <= 7).then(2)
    .when(pl.col("n") <= 15).then(3).otherwise(4)
)["b"].to_numpy()


def row_hits(preds: pl.DataFrame) -> np.ndarray:
    hits = (
        base.join(local_labels, on=["session", "type"]).join(preds, on=["session", "type"], how="left")
        .with_columns(h=pl.col("pred").list.head(K).list.set_intersection(pl.col("gt")).list.len()
                      .fill_null(0).clip(upper_bound=K))
        .sort("row")["h"]
    )
    return hits.to_numpy().astype(np.float64)


def score_from(hits: np.ndarray, w: np.ndarray | None = None, mask: np.ndarray | None = None) -> float:
    w = np.ones_like(hits) if w is None else w
    if mask is not None:
        w = w * mask
    h = np.bincount(type_idx, weights=w * hits, minlength=3)
    d = np.bincount(type_idx, weights=w * denom, minlength=3)
    return float((TYPE_W * h / np.maximum(d, 1e-12)).sum())


pop_clicks_val = popular(local_val, 0)
pop_orders_val = popular(local_val, 2)
HITS: dict[str, np.ndarray] = {}
ROWS: list[dict] = []


def evaluate(label: str, mats: dict, note: str):
    with step(f"evaluate {label}"):
        pools = candidate_pools_chunked(local_val, mats)
        preds = apply_rules(pools, pop_clicks_val, pop_orders_val)
        rec = recall_at_k(preds, local_labels)
        HITS[label] = row_hits(preds)
        ceil = {f"ceiling K={k}": ceiling_at(pools, local_labels, k) for k in (20, 100)}
        del pools, preds
        gc.collect()
    ROWS.append({"variant": label, "change": note, **rec, **ceil})
    print(f"  {label}: score {rec['score']:.4f} · clicks {rec['clicks']:.4f} · carts {rec['carts']:.4f} · "
          f"orders {rec['orders']:.4f} · ceiling K=100 {ceil['ceiling K=100']:.4f}")


def mats_for(dedup_latest=False, top40=False, decay=False, forward=False) -> dict:
    tk = (lambda n: TOPK_MAX) if top40 else (lambda n: V1_TOPK[n])
    co = "carts_orders_latest" if dedup_latest else "carts_orders"
    cl = "clicks_decay" if decay else "clicks"
    mats = {"carts_orders": load_matrix(co, tk("carts_orders")), "buy2buy": load_matrix("buy2buy", tk("buy2buy")),
            "clicks": load_matrix(cl, tk("clicks"))}
    if forward:
        mats["buy_forward"] = load_matrix("buy_forward", tk("buy_forward"))
    return mats


VARIANTS = {
    "V1": ({}, "none (reference of this notebook)"),
    "A1": ({"dedup_latest": True}, "duplicates as in the reference"),
    "A2": ({"top40": True}, "top 40 neighbors"),
    "A3": ({"decay": True}, "1 h decay on clicks"),
    "A4": ({"forward": True}, "+ buy-forward matrix"),
}
for label, (flags, note) in VARIANTS.items():
    evaluate(label, mats_for(**flags), note)

# %%
def paired_bootstrap(a: str, b: str, n_boot: int = N_BOOT, mask: np.ndarray | None = None) -> tuple[float, float, float]:
    rng = np.random.default_rng(123)
    n_sess = int(sess_idx.max()) + 1
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        w = rng.poisson(1.0, n_sess).astype(np.float64)[sess_idx]
        diffs[i] = score_from(HITS[a], w, mask) - score_from(HITS[b], w, mask)
    point = score_from(HITS[a], mask=mask) - score_from(HITS[b], mask=mask)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return point, lo, hi


with step("bootstrap"):
    deltas = {lab: paired_bootstrap(lab, "V1") for lab in VARIANTS if lab != "V1"}
adopted = [lab for lab, (_, lo, _) in deltas.items() if lo > 0]
print("adopted:", adopted or "none")

# %% [markdown]
# ### 5.1 Final variant: the adopted changes, together
#
# I combine only what passed the decision rule. If nothing passed, or only one did, there is nothing to combine.

# %%
if len(adopted) >= 2:
    flags = {k: v for lab in adopted for k, v in VARIANTS[lab][0].items()}
    evaluate("V1.1", mats_for(**flags), " + ".join(VARIANTS[lab][1].lstrip("+ ") for lab in adopted))
    with step("bootstrap V1.1"):
        deltas["V1.1"] = paired_bootstrap("V1.1", "V1")

res = pl.DataFrame(ROWS).rename({"score": "total score"})
delta_df = pl.DataFrame(
    [{"variant": k, "gain": v[0], "CI 2.5%": v[1], "CI 97.5%": v[2]} for k, v in deltas.items()]
)
table = res.join(delta_df, on="variant", how="left")
display(table.with_columns(pl.col(pl.Float64).round(4)))

# %%
order = list(deltas)[::-1]
fig, ax = plt.subplots(figsize=(10, 0.55 * len(order) + 1.2))
for y, lab in enumerate(order):
    p, lo, hi = deltas[lab]
    ax.plot([lo, hi], [y, y], color="#9a9a9a", lw=2.5, solid_capstyle="round")
    ax.plot(p, y, "o", ms=8, color=INK)
    ax.text(hi, y + 0.28, f"{p:+.4f}".replace(".", ","), ha="right", va="bottom", color=INK, fontsize=9)
ax.axvline(0, color=INK_2, lw=1)
ax.set_yticks(range(len(order)), [f"{lab} · {dict(VARIANTS).get(lab, (None, 'combination'))[1]}" for lab in order])
ax.set_ylim(-0.6, len(order) - 0.2)
ax.set_xlabel("score gain over V1 (point and 95% interval, paired bootstrap)")
ax.set_title("Ablations: what each change adds to V1")
ax.grid(axis="y", visible=False)
show("v11_01_ablacoes")

# %%
R = {r["variant"]: r for r in ROWS}
lines = []
for lab in VARIANTS:
    if lab == "V1":
        continue
    p, lo, hi = deltas[lab]
    lines.append(f"- **{lab}, {VARIANTS[lab][1].lstrip('+ ')}: {br(p, 4, True)}** (CI {br(lo, 4, True)} to {br(hi, 4, True)}), "
                 f"{'adopted' if lab in adopted else 'rejected'}. Ceiling with 100 candidates: {br(R['V1']['ceiling K=100'], 3)} → {br(R[lab]['ceiling K=100'], 3)}.")
final = "V1.1" if "V1.1" in R else (adopted[0] if adopted else "V1")
display(Markdown(f"**Reading.** V1 = {br(R['V1']['score'])}. By the rule written before:\n\n" + "\n".join(lines)
                 + f"\n\n**Final variant ({' + '.join(adopted) or 'no change'}): {br(R[final]['score'])}**"
                 + (f", {br(deltas[final][0], 4, True)} over V1 (CI {br(deltas[final][1], 4, True)} to {br(deltas[final][2], 4, True)})." if final in deltas else ".")))

# %% [markdown]
# ### 5.2 Where each change gains: by length of visible history

# %%
by_bucket = []
for lab in deltas:
    for bi, (bname, _, _) in enumerate(buckets):
        mask = (bucket_of == bi).astype(np.float64)
        by_bucket.append({"variant": lab, "visible history": bname,
                          "gain": score_from(HITS[lab], mask=mask) - score_from(HITS["V1"], mask=mask)})
by_bucket = pl.DataFrame(by_bucket)
display(by_bucket.pivot(on="visible history", index="variant", values="gain").with_columns(pl.col(pl.Float64).round(4)))

# %% [markdown]
# ## 6. Custo e resultados salvos

# %%
display(pl.DataFrame(STEP_LOG))
print(f"Total time: {sum(s['seconds'] for s in STEP_LOG if not s['step'].startswith('matrix ')) / 60:,.1f} min · "
      f"actual peak memory of the process: {max(s['peak_gb'] for s in STEP_LOG):,.1f} GB")
RESULTS.update({
    "versions": {"python": platform.python_version(), "polars": pl.__version__},
    "params": {"tail": TAIL, "topk_max": TOPK_MAX, "v1_topk": V1_TOPK, "matrices": MATRICES, "n_boot": N_BOOT},
    "results": table.to_dicts(),
    "adopted": adopted,
    "by_length": by_bucket.to_dicts(),
    "matrix_cost_s": MAT_COST,
    "cost": STEP_LOG,
})
_ = (WORK_DIR / "results_v11.json").write_text(json.dumps(RESULTS, indent=2, ensure_ascii=False, default=str))

# %% [markdown]
# ## 7. Conclusions

# %%
display(Markdown(f"""
| | |
|---|---|
| Local score | **{final} = {br(R[final]['score'])}** against V1 = {br(R['V1']['score'])} |
| Adotadas | {', '.join(f"{a} ({br(deltas[a][0], 4, True)})" for a in adopted) or 'none'} |
| Rejected | {', '.join(f"{a} ({br(deltas[a][0], 4, True)})" for a in VARIANTS if a != 'V1' and a not in adopted) or 'none'} |
| For the ranker | 40 neighbors: ceiling with 100 candidates from {br(R['V1']['ceiling K=100'], 3)} to {br(R['A2']['ceiling K=100'], 3)} |
| Cost (4 CPUs) | 6 matrices in {sum(MAT_COST.values()) / 60:.0f} min; peak memory of {max(s['peak_gb'] for s in STEP_LOG):.0f} GB |
"""))

# %% [markdown]
# **Next step:** [notebook 04](04_ranker.py), a ranker over the candidates of the 40-neighbor matrices.
