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
# # OTTO V2.1: conversion features in the ranker
#
# **OTTO series, notebook 5 of 5** · previous: [04 · V2 ranker](04_ranker.py) · next: none yet
#
# > **Corrected version (2026-12-23).** In earlier versions, a bug in the last-30-actions filter left out of the matrices every
# > session with fewer than 30 events. This run uses the new matrices.
#
# **Starting point** ([notebook 04](04_ranker.py)): the V2 ranker is evaluated
# on the half of validation it did not see in training. Carts and orders add up to 90% of the score weight, so the target is **purchases**.
#
# **Hypothesis:** V2 knows *when* an item was seen, but not whether that item *is usually bought*. Two items seen
# a minute ago get almost the same features, even if one becomes a purchase 10 times more than the other.
#
# **What I test**, two groups of features:
#
# | Group | Question it answers | Where it comes from |
# |---|---|---|
# | A · item conversion | does this item usually go to the cart? and from the cart to the order? is it trending? | only weeks **before** validation |
# | B · session × item | did the person return to the item in another visit? how long did they stay on it? how long ago did it go to the cart? | visible part of the session |
#
# **Decision rule, written before running.** There is a single main comparison: V2.1 (V2 + A + B) against V2. I adopt V2.1 if:
#
# 1. the 95% interval of the gain (paired bootstrap by session) lies entirely above zero; **and**
# 2. the gain in carts and orders is positive with all three training seeds. The bootstrap only measures the chance of sessions; training
#    again with another seed also changes the score, and a gain smaller than that variation is worth nothing.
#
# Groups A and B alone serve to understand where the gain comes from, not to decide.
#
# **Scope:** local validation only, no submission.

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

V1_TOPK = {"carts_orders": 15, "buy2buy": 15, "clicks_decay": 20, "buy_forward": 20}   # V1.1 rules
N_HIST, N_NB = 40, 40              # candidates: up to 40 from history + 40 click neighbors + 40 buy neighbors
N_CHUNKS = int(os.environ.get("OTTO_N_CHUNKS", 8))
TRAIN_CLICK_SESS = int(os.environ.get("OTTO_TRAIN_CLICK_SESS", 150_000))   # sessions drawn for the click model
MAX_TRAIN_SESS = int(os.environ.get("OTTO_MAX_TRAIN_SESS", 200_000))       # cap of sessions per model
SEEDS = [42, 43, 44]               # training seeds for carts and orders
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
# ## 2. Data, validation and matrices
#
# Data, split and metric are exact copies of the earlier notebooks. The 40-neighbor matrices come ready from
# notebook 03, attached as a source: the split is deterministic, so they match this same validation. The check
# is in section 3: the V1.1 rules have to repeat the score of notebook 03.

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


def previous(name: str) -> dict:
    hits = sorted(INPUT_DIR.rglob(name))
    assert hits, f"{name} not found: attach the previous notebook as a source"
    return json.loads(hits[0].read_text())


PREV3 = previous("results_v11.json")
assert set(PREV3["adopted"]) == {"A3", "A4"}, f"the V1.1 of this notebook is A3 + A4, but 03 adopted {PREV3['adopted']}"
REF_V11 = {r["variant"]: r["total score"] for r in PREV3["results"]}["V1.1"]
REF_HALF = {r["model"]: r["score"] for r in previous("results_v2.json")["same_half"]}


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
print(f"validation: {fmt_int(local_val['session'].n_unique())} sessions")
REAL_DATA = local_val["session"].n_unique() > 1_000_000

# %% [markdown]
# ### 2.1 Conversion per item, from the past only
#
# The unit is the **session**: out of every 100 sessions that touched the item, how many put it in the cart and how many ordered it.
# Counting events would inflate items someone clicked ten times.
#
# An item with 1 session and 1 purchase does not convert 100%. So each rate is pulled toward the overall average, as if the item already
# had `M` sessions with the average rate: with few sessions the average counts; with many, the item itself counts.

# %%
M = 20.0


def item_conversion(events: pl.DataFrame, end_ts: int, n_chunks: int = 8) -> tuple[pl.DataFrame, dict]:
    parts = []
    for c in range(n_chunks):                 # by blocks of sessions: the session × item pair does not fit comfortably in memory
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


with step("conversion per item"):
    assert local_train["ts"].max() < split_ts <= local_val["ts"].min(), "conversion cannot see the validation week"
    ITEM_CV, CV_PRIOR = item_conversion(local_train, split_ts)

# check against a direct computation in Python, on random items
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
print(f"{fmt_int(ITEM_CV.height)} items · checked on {len(probe)} items")
print("overall rates:", {k: round(v, 4) for k, v in CV_PRIOR.items()})
display(ITEM_CV.filter(pl.col("past_sess") >= 100).select(
    pl.col("cv_cart", "cv_order", "cv_cart_order").quantile(0.1).name.suffix(" p10"),
    pl.col("cv_cart", "cv_order", "cv_cart_order").quantile(0.9).name.suffix(" p90")).with_columns(pl.all().round(4)))

# %%
def load_matrix(name: str, topk: int = 40) -> pl.DataFrame:
    hits = sorted(INPUT_DIR.rglob(f"covisit_{name}.parquet"))
    assert hits, f"covisit_{name}.parquet not found: attach notebook 03 as a source"
    return pl.read_parquet(hits[0]).filter(pl.col("rank") < topk)


with step("load matrices"):
    MATS40 = {n: load_matrix(n) for n in V1_TOPK}
for n, m in MATS40.items():
    print(f"  {n}: {fmt_int(m.height)} rows")

# %% [markdown]
# ## 3. V1.1 rules (reference)
#
# Same code as notebook 03. V1.1 uses `clicks_decay` instead of `clicks` and the `buy_forward` matrix as extra votes.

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




def as_rule_mats(mats: dict, topk: dict) -> dict:
    out = {"carts_orders": mats["carts_orders"], "buy2buy": mats["buy2buy"], "clicks": mats["clicks_decay"],
           "buy_forward": mats["buy_forward"]}
    keys = {"carts_orders": "carts_orders", "buy2buy": "buy2buy", "clicks": "clicks_decay", "buy_forward": "buy_forward"}
    return {k: v.filter(pl.col("rank") < topk[keys[k]]) for k, v in out.items()}


pop_clicks_val = popular(local_val, 0)
pop_orders_val = popular(local_val, 2)
with step("V1.1 rules"):
    rule_mats = as_rule_mats(MATS40, V1_TOPK)
    preds_rules = apply_rules(candidate_pools_chunked(local_val, rule_mats), pop_clicks_val, pop_orders_val)
    rec_rules_full = recall_at_k(preds_rules, local_labels)
    del rule_mats
print({k: round(v, 4) for k, v in rec_rules_full.items()})
if REAL_DATA:
    assert abs(rec_rules_full["score"] - REF_V11) < 5e-4, (rec_rules_full, REF_V11)

# %% [markdown]
# ## 4. Training and evaluation halves
#
# The split is by session (`hash` of the session), so no session appears in both halves. For training, I use the sessions
# with a cart or order label (all of them) and a sample of the others for the click model.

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
print(f"evaluation: {fmt_int(eval_ids.height)} sessions · training: {fmt_int(train_ids.height)} sessions "
      f"({fmt_int(buy_label_ids.height)} with a buy label + {fmt_int(other_ids.height)} drawn)")

# %% [markdown]
# ## 5. Candidates and features
#
# The candidates and the 30 features of V2 are an exact copy of notebook 04. The 14 new ones go alongside them.
#
# **Visit:** a gap of more than 30 min without events opens a new visit within the same session (OTTO sessions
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
        dwell=pl.col("stay").fill_null(0).clip(upper_bound=VISIT_GAP).sum(),        # time until the next event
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


# check of group B against Python loops, on random sessions with at least 3 events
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
print(f"session × item features checked on {chk['session'].n_unique()} sessions")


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


with step("features (training)"):
    TRAIN = pl.concat(list(chunked(train_ids, lambda v: add_targets(build_all(v, MATS40)))))
print(f"training rows: {fmt_int(TRAIN.height)} · features: {len(FEATS)} from V2 + {len(FEATS_A)} from group A + {len(FEATS_B)} from group B")

# %% [markdown]
# ### 5.1 Does the hypothesis make sense in the data?
#
# Before training: among items **already seen** in the session, does past conversion rate separate those that become orders?
# I look only at the training half, so as not to choose anything based on evaluation.

# %%
seen = TRAIN.filter((pl.col("in_hist") == 1) & (pl.col("past_sess") >= 20)).select("cv_order", "n_visits", "y_carts", "y_orders")
quint = seen.with_columns(band=pl.col("cv_order").qcut(5, labels=["1 (smallest)", "2", "3", "4", "5 (largest)"], allow_duplicates=True)).group_by(
    "band").agg(pairs=pl.len(), mean_conversion=pl.col("cv_order").mean(), becomes_cart=pl.col("y_carts").mean(),
                 becomes_order=pl.col("y_orders").mean()).sort("mean_conversion")
display(quint.with_columns(pl.col(pl.Float64, pl.Float32).round(4)))
by_visits = seen.group_by(visits=pl.col("n_visits").clip(upper_bound=4).cast(pl.Int32)).agg(
    pairs=pl.len(), becomes_cart=pl.col("y_carts").mean(), becomes_order=pl.col("y_orders").mean()).sort("visits")
display(by_visits.with_columns(pl.col(pl.Float64).round(4)))
del seen

# %% [markdown]
# ## 6. Training
#
# Same parameters, sessions and early stopping as V2; only the columns and the seed change. Clicks trains once per set,
# because it weighs 0.1 in the score and is not the target. Carts and orders train with three seeds in V2 and in V2.1.

# %%
SETS = {"V2": FEATS, "V2 + A": FEATS + FEATS_A, "V2 + B": FEATS + FEATS_B, "V2.1": FEATS_ALL}
PLAN = [(v, t, sd) for t in TYPES for v in SETS for sd in SEEDS
        if (sd == SEED and (t != "clicks" or v in ("V2", "V2.1"))) or (t != "clicks" and v in ("V2", "V2.1"))]
MODELS, TRAIN_INFO = {}, []
TRAIN_FILE = WORK_DIR / "train_tmp.parquet"      # on disk, so the whole table does not occupy memory during training
TRAIN.write_parquet(TRAIN_FILE)
del TRAIN
gc.collect()
for t in TYPES:
    y = f"y_{t}"
    with step(f"training {t} ({sum(p[1] == t for p in PLAN)} models)"):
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
            TRAIN_INFO.append({"model": v, "type": t, "seed": sd, "trees": m.best_iteration_,
                               "ndcg@20 (internal validation)": m.best_score_["valid_0"]["ndcg@20"],
                               "segundos": round(time.perf_counter() - t0, 1)})
            gc.collect()
        del tr, va
        gc.collect()
display(pl.DataFrame(TRAIN_INFO))
TRAIN_FILE.unlink()

# %% [markdown]
# ## 7. Evaluation on the other half
#
# The recall of a type depends only on the sessions with a label of that type. So each model scores only those sessions: the score
# is the same, with much less computation.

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
                           .select("session", "pred", type=pl.lit(t), model=pl.lit(v), seed=pl.lit(sd)))
    return out


with step("evaluation"):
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
    """Hits per row. A type without its own model uses V2's (clicks of A, B and of the other seeds)."""
    picks = [(v if (v, t, sd) in MODELS else (v if (v, t, SEED) in MODELS else "V2"),
              t, sd if (v, t, sd) in MODELS else SEED) for t in TYPES]
    lists = pl.concat([ranked.filter((pl.col("model") == a) & (pl.col("type") == t) & (pl.col("seed") == b)) for a, t, b in picks])
    full = lists.select("session", "type", "pred").join(rules_eval.rename({"pred": "rule"}), on=["session", "type"], how="right")
    return row_hits(full.select("session", "type", pred=pl.concat_list(
        pl.col("pred").fill_null(pl.lit([], dtype=pl.List(pl.Int32))), "rule").list.unique(maintain_order=True).list.head(K)))


H = {("V1.1", SEED): row_hits(rules_eval)}
H |= {(v, SEED): model_hits(v, SEED) for v in SETS}
H |= {(v, sd): model_hits(v, sd) for v in ("V2", "V2.1") for sd in SEEDS[1:]}


def as_row(name, r):
    return {"model": name, **dict(zip(TYPES, map(float, r))), "total score": float(TYPE_W @ r)}


res = pl.DataFrame([as_row(v, recalls(H[v, SEED])) for v in ["V1.1", *SETS]])
display(res.with_columns(pl.col(pl.Float64).round(4)))
if REAL_DATA:       # V2 has to repeat notebook 04
    ref = dict(zip(res["model"], res["total score"]))
    assert abs(ref["V1.1"] - REF_HALF["V1.1"]) < 5e-4 and abs(ref["V2"] - REF_HALF["V2"]) < 1e-3, (ref, REF_HALF)

# %% [markdown]
# ### 7.1 Is the gain real? Chance of sessions and chance of training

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
    for label, pt, smp in [("total score", TYPE_W @ d, b @ TYPE_W), *[(t, d[i], b[:, i]) for i, t in enumerate(TYPES)]]:
        lo, hi = np.percentile(smp, [2.5, 97.5])
        gain_rows.append({"model": v, "measure": label, "gain": float(pt), "ci_2_5": float(lo), "ci_97_5": float(hi)})
gains = pl.DataFrame(gain_rows)
display(gains.with_columns(pl.col(pl.Float64).round(4)))

seed_rows = []
for sd in SEEDS:
    a, b = recalls(H["V2", sd]), recalls(H["V2.1", sd])
    seed_rows.append({"seed": sd, "V2 score": float(TYPE_W @ a), "V2.1 score": float(TYPE_W @ b), "score gain": float(TYPE_W @ (b - a)),
                      "carts gain": float(b[1] - a[1]), "orders gain": float(b[2] - a[2])})
seeds = pl.DataFrame(seed_rows)
display(seeds.with_columns(pl.col(pl.Float64).round(4)))
print(f"V2 variation from changing only the seed (max − min): {seeds['V2 score'].max() - seeds['V2 score'].min():.4f}")

main = gains.filter((pl.col("model") == "V2.1") & (pl.col("measure") == "total score")).row(0, named=True)
cond1 = main["ci_2_5"] > 0
cond2 = bool((seeds["carts gain"] > 0).all() and (seeds["orders gain"] > 0).all())
DECISION = "adopt V2.1" if cond1 and cond2 else "keep V2"
print(f"V2.1 − V2: {main['gain']:+.4f} (95% CI: {main['ci_2_5']:+.4f} to {main['ci_97_5']:+.4f}) · CI above zero: {cond1} · "
      f"carts and orders positive in the 3 seeds: {cond2} → {DECISION}")

# %%
fig, ax = plt.subplots(figsize=(9, 2.8))
g = gains.filter(pl.col("measure") == "total score")
for i, r in enumerate(g.iter_rows(named=True)):
    ax.plot([r["ci_2_5"], r["ci_97_5"]], [i, i], color=COLORS["clicks"], lw=2)
    ax.plot(r["gain"], i, "o", ms=8, color=COLORS["clicks"], markeredgecolor="white")
    ax.annotate(f"{r['gain']:+.4f}", (r["gain"], i), xytext=(0, 9), textcoords="offset points", ha="center", color=INK)
ax.axvline(0, color=INK_2, lw=1)
ax.set_yticks(range(g.height), ["A · item conversion", "B · session × item", "V2.1 (A + B)"])
ax.set_ylim(-0.5, g.height - 0.3)
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:+.4f}".replace(".", ",")))
ax.grid(axis="y", visible=False)
ax.set_title("Score gain over V2 (point and 95% CI)")
plt.tight_layout()
show("v21_01_ganhos")

# %% [markdown]
# ### 7.2 Where the gain shows up, by type and session length
#
# In notebook 04, the weak spots were carts and orders in sessions with 16 or more events.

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
            cut_rows.append({"type": t, "visible history": b, "rows": int(m.sum()), **r, "gain": r["V2.1"] - r["V2"]})
cut = pl.DataFrame(cut_rows)
display(cut.with_columns(pl.col(pl.Float64).round(4)))

# %% [markdown]
# ### 7.3 What V2.1 uses: share of the gain per new feature

# %%
IMPORTANCE = {t: dict(zip(FEATS_ALL, map(float, MODELS["V2.1", t, SEED].booster_.feature_importance("gain")))) for t in TYPES}
imp = pl.DataFrame([{"feature": f, "group": "A" if f in FEATS_A else "B",
                     **{t: IMPORTANCE[t][f] / sum(IMPORTANCE[t].values()) for t in TYPES}} for f in FEATS_A + FEATS_B])
display(imp.sort("orders", descending=True).with_columns(pl.col(pl.Float64).round(4)))

# %% [markdown]
# ## 8. Resultados salvos

# %%
display(pl.DataFrame(STEP_LOG))
print(f"Total time: {sum(x['seconds'] for x in STEP_LOG) / 60:,.1f} min · "
      f"actual peak memory of the process: {max(x['peak_gb'] for x in STEP_LOG):,.1f} GB")
RESULTS.update({
    "versions": {"python": platform.python_version(), "polars": pl.__version__, "lightgbm": lgb.__version__},
    "params": {"M": M, "visit_gap": VISIT_GAP, "seeds": SEEDS, "lgb": LGB_PARAMS, "n_boot": N_BOOT, "A": FEATS_A, "B": FEATS_B},
    "overall_rates": CV_PRIOR, "conversion_by_band": quint.to_dicts(), "by_visits": by_visits.to_dicts(),
    "results": res.to_dicts(), "gains_over_v2": gains.to_dicts(), "seeds": seeds.to_dicts(), "decision": DECISION,
    "by_type_and_length": cut.to_dicts(), "training": TRAIN_INFO, "v21_importance": IMPORTANCE, "cost": STEP_LOG,
})
_ = (WORK_DIR / "results_v21.json").write_text(json.dumps(RESULTS, indent=2, ensure_ascii=False, default=str))
ranked.filter((pl.col("model") == "V2.1") & (pl.col("seed") == SEED)).write_parquet(WORK_DIR / "lists_V21_evaluation.parquet")

# %% [markdown]
# ## 9. Limitations
#
# - Conversion comes only from earlier weeks, but the matrices, rules and popularity of V2 use visible events of the
#   evaluated week itself, as in the competition protocol.
# - Conversion rate says what *is usually* bought after being seen. It does not say that recommending the item causes the purchase.
# - No hyperparameter search: `M = 20` and the 30-min cut per visit are reasonable choices, not tuned.
# - The evaluation half had already served to evaluate V2. With one main comparison defined beforehand, the risk of choosing by
#   luck is small, but grows with each new experiment on the same half.
