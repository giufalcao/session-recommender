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
# # OTTO: EDA and baseline with validation faithful to the official metric
#
# **OTTO series, notebook 1 of 5** · previous: none, the series starts here · next: [02 · V1 co-visitation](02_covisitation.py)
#
# **Competition:** [OTTO – Multi-Objective Recommender System](https://www.kaggle.com/competitions/otto-recommender-system)
# · **Dados:** CC-BY 4.0 (OTTO GmbH & Co KG)
#
# The problem: given the start of an e-commerce session (clicks, carts and orders),
# predict what the person will **click next**, **add to cart** and **order** until the end of the session.
#
# Este notebook faz quatro coisas, nesta ordem:
#
# 1. **Efficient ingestion.** Converts the 11.3 GB of JSON into Parquet with minimal types, measuring time and memory.
# 2. **Decision-oriented EDA.** Each chart answers a question that changes the model.
# 3. **Faithful local validation.** Reproduces the organizers' protocol (time split and random truncation),
#    checks labels and metric against reference implementations, and only then measures anything.
# 4. **Baselines with ablation.** Popularity → session history → history weighted by type,
#    plus a theoretical ceiling, which shows how much can be gained without looking outside the session.
#
# > Principle: no model number is worth anything before the metric and the split are verified.

# %% [markdown]
# ## 0. The competition rubric, and what it implies
#
# The *Evaluation* page defines the score as a weighted average of Recall@20 by event type:
#
# $$\text{score} = 0.10 \cdot R_{clicks} + 0.30 \cdot R_{carts} + 0.60 \cdot R_{orders}$$
#
# $$R_{type} = \frac{\sum_i \left| \text{pred}_{i,type}^{(\le 20)} \cap \text{gt}_{i,type} \right|}{\sum_i \min(20, |\text{gt}_{i,type}|)}$$
#
# | Rule detail | Practical consequence |
# |---|---|
# | Orders weigh 60%, carts 30%, clicks 10% | A point of recall in orders is worth 6× a point in clicks. Modeling should favor purchase intent. |
# | The ground truth for **clicks** is only the **next** click | Clicks is a *next-item* task: recency dominates. |
# | The ground truth for **carts/orders** is the **set** of everything that happens until the end of the session | These are *set* tasks: frequency and interaction type matter more than order. |
# | Denominator `min(20, |gt|)` and micro-average over sessions | Sessions with many labels weigh more; the score is not the mean recall per session. |
# | Predictions truncated at 20 | Each position in the list is a scarce resource, to be split between history and new items. |
# | Session-type pairs without a label do not enter the denominator | A session with no future order does not penalize the orders list. |
#
# Submission: `session_type,labels`, one line per session-type pair (`12906577_orders`), up to 20 `aid` separated by spaces.
# The competition closed on 2023-01-31; the data rule is CC BY 4.0.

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
    """The mount path of competition data changed between Kaggle versions: look for train.jsonl."""
    if "OTTO_DATA_DIR" in os.environ:
        return Path(os.environ["OTTO_DATA_DIR"])
    hits = sorted(Path("/kaggle/input").rglob("train.jsonl"))
    assert hits, "train.jsonl not found in /kaggle/input"
    return hits[0].parent


DATA_DIR = find_data_dir()
WORK_DIR = Path(os.environ.get("OTTO_WORK_DIR", "/kaggle/working"))
WORK_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
TEST_DAYS = 7      # the Kaggle test week has 7 days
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
print(f"CPUs: {os.cpu_count()} · total RAM: {psutil.virtual_memory().total / 1e9:.1f} GB")
print(f"Dados: {DATA_DIR}")

# %% [markdown]
# Instrumentation: every heavy step goes through `step()`, which records time and resident memory (RSS).
# The final cost table comes from here.

# %%
STEP_LOG: list[dict] = []


@contextmanager
def step(name: str):
    proc = psutil.Process()
    t0 = time.perf_counter()
    yield
    dt = time.perf_counter() - t0
    rss = proc.memory_info().rss / 1e9
    STEP_LOG.append({"step": name, "seconds": round(dt, 1), "rss_gb": round(rss, 2)})
    print(f"[{name}] {dt:,.1f} s · RSS {rss:,.2f} GB")


# %% [markdown]
# Chart style: one fixed color per event type across the notebook
# (categorical palette checked for color blindness), light grid and gray text.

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
RESULTS: dict = {}   # key numbers, saved to results.json at the end (for the README and to compare versions)


def show(name: str):
    """Saves the current figure as PNG (notebook output) and shows it."""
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
# ## 2. Ingestion: JSON Lines → Parquet with minimal types
#
# `train.jsonl` holds 11.3 GB of nested JSON (one line per session, with the list of events).
# Reading it all at once with `pandas.read_json` runs out of memory. The strategy:
#
# - read the file in **byte blocks** aligned on `\n` (never holding the whole JSON);
# - parse each block with the polars NDJSON reader, which is multithreaded, with an **explicit schema** (no inference);
# - "explode" the event list and shrink the types.
#
# | Column | Type | Why |
# |---|---|---|
# | `session` | int32 | maximum ≈ 14.6 M |
# | `aid` | int32 | maximum ≈ 1.86 M |
# | `ts` | int32 (seconds) | the original is in ms; dividing by 1000 fits int32 with no relevant loss |
# | `type` | uint8 | 0 = clicks, 1 = carts, 2 = orders |
#
# That is 13 bytes per event: ~2.8 GB for the 216 M training events. The Parquet is kept in the notebook output,
# so the next notebooks (co-visitation, ranker) can attach it without converting again.

# %%
JSON_SCHEMA = {
    "session": pl.Int32,
    "events": pl.List(pl.Struct({"aid": pl.Int32, "ts": pl.Int64, "type": pl.Utf8})),
}


def iter_jsonl_blocks(path: Path, block_bytes: int = int(os.environ.get("OTTO_BLOCK_MB", 512)) * 2**20):
    """Reads a JSONL in blocks of ~block_bytes that always end at a line break."""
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
            if cut == 0:          # line longer than the block: keep accumulating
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


with step("ingest train.jsonl"):
    train = load_events("train")
with step("ingest test.jsonl"):
    test = load_events("test")

for name, df in [("train", train), ("test", test)]:
    src = (DATA_DIR / f"{name}.jsonl").stat().st_size / 1e9
    pq = (WORK_DIR / f"otto_{name}.parquet").stat().st_size / 1e9
    print(f"{name:5s}: JSON {src:6.2f} GB → Parquet {pq:5.2f} GB · in memory {df.estimated_size() / 1e9:5.2f} GB · {fmt_int(df.height)} events")

train.head()

# %% [markdown]
# ### 2.1 Quality checks
#
# Before any analysis, confirm the assumptions the rest of the notebook depends on:
# no nulls, contiguous and sorted sessions, events in time order within the session,
# and train and test disjoint in time and in session ids.

# %%
def quality_report(df: pl.DataFrame, name: str) -> dict:
    same_session = pl.col("session").diff() == 0
    r = df.select(
        nulls=pl.sum_horizontal(pl.all().null_count()),
        sessions_out_of_order=(pl.col("session").diff() < 0).sum(),
        ts_decreasing_in_session=((pl.col("ts").diff() < 0) & same_session).sum(),
        invalid_types=(pl.col("type") > 2).sum(),
        aid_zero=(pl.col("aid") == 0).sum(),
    ).row(0, named=True)
    return {"base": name, **r}


with step("quality checks"):
    qr = pl.DataFrame([quality_report(train, "train"), quality_report(test, "test")])
    # exact duplicates, on a 10% sample of sessions (the memory cost of a full hash is not worth it)
    dup = (
        train.filter(pl.col("session") % 10 == 0)
        .select(pl.struct(pl.all()).is_duplicated().mean())
        .item()
    )
display(qr)

assert qr["nulls"].sum() == 0
assert qr["sessions_out_of_order"].sum() == 0
assert qr["ts_decreasing_in_session"].sum() == 0
assert qr["invalid_types"].sum() == 0
assert train["session"].max() < test["session"].min(), "test session ids should come after the training ones"
assert train["ts"].max() <= test["ts"].min() + 1, "test should start after training ends"
print(f"Exactly duplicated events (10% sample of sessions): {fmt_pct(dup, 2)}")

# %% [markdown]
# **Reading.** The conversion takes 5 to 10 min, depending on the machine Kaggle allocates, and turns 11.3 GB of JSON into 1.66 GB of Parquet (2.8 GB in memory).
# All assumptions hold: no nulls, contiguous and sorted sessions, `ts` monotonic within the session.
# About 0.5% of events are exact repeats (same item, type and second), probably double clicks.
# I do not remove them: the test has the same noise, and the metric treats labels as a set.
# `aid = 0` appears in 44 training events. The official `labels.py` would ignore a click on `aid 0`
# (the code tests `if prev_labels[label]`, and 0 is false in Python); here it is treated as a normal item. The difference is irrelevant at this scale.

# %% [markdown]
# ## 3. EDA
#
# ### 3.1 Overview

# %%
def overview(df: pl.DataFrame, name: str) -> dict:
    r = df.select(
        sessions=pl.col("session").n_unique(),
        items=pl.col("aid").n_unique(),
        events=pl.len(),
        start=pl.from_epoch(pl.col("ts").min(), time_unit="s"),
        end=pl.from_epoch(pl.col("ts").max(), time_unit="s"),
    ).row(0, named=True)
    r["days"] = round((r["end"] - r["start"]).total_seconds() / 86400, 1)
    r["events_per_session"] = round(r["events"] / r["sessions"], 2)
    return {"base": name, **r}


with step("overview"):
    ov = pl.DataFrame([overview(train, "train"), overview(test, "test")])
display(ov)

test_aids = test.select(pl.col("aid").unique())
train_aids = train.select(pl.col("aid").unique())
cold_items = test_aids.join(train_aids, on="aid", how="anti").height
cold_events = test.join(train_aids, on="aid", how="anti").height
print(f"Test items never seen in training: {fmt_int(cold_items)} ({fmt_pct(cold_items / test_aids.height, 2)} of items, "
      f"{fmt_pct(cold_events / test.height, 2)} of events)")
del test_aids, train_aids

# %% [markdown]
# **Reading.** 12.9 M sessions, 1.86 M items and 217 M events in exactly 4 weeks (midnight to midnight in Berlin);
# the test is the following week, with 1.67 M sessions. **Every test item appears in training**: there is no item cold start,
# so co-occurrence methods cover the whole catalog.

# %% [markdown]
# ### 3.2 Event types and funnel
#
# *Question:* how rare are carts and orders? It tells how much signal exists for the objectives that weigh 90% of the score.

# %%
with step("types and funnel"):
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
ax.set_title("Share of training events")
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
ax.set_title("Sessions with at least one event of the type")
ax.grid(axis="y", visible=False)
plt.tight_layout()
show("01_tipos_funil")

# %% [markdown]
# **Reading.** 90% of events are clicks; carts are 7.8% and orders 2.4%. Only 29.5% of sessions have any cart
# and 12.6% any order. The 90% of the score that comes from carts and orders depends on a minority of sessions with purchase signal,
# which is why the denominator of those two types is much smaller than that of clicks (see section 4).

# %% [markdown]
# ### 3.3 Session length and duration
#
# *Question:* how much history is there per session? If most are short, a history-only model
# has nothing to work with, and candidates have to come from outside the session.

# %%
with step("session length"):
    test_len = test.group_by("session").len()["len"].to_numpy()
    train_len = sess["n"].to_numpy()

bins = np.unique(np.logspace(0, np.log10(max(train_len.max(), test_len.max()) + 1), 45).astype(int))
fig, ax = plt.subplots(figsize=(10, 3.8))
for name, arr in [("train (full sessions)", train_len), ("test (truncated sessions)", test_len)]:
    h, edges = np.histogram(arr, bins=bins)
    dens = h / h.sum() / np.diff(edges)          # normalize by bin width (log bins have different widths)
    dens = np.where(h > 0, dens, np.nan)         # empty bins must not become a vertical drop on the log axis
    ax.step(edges[:-1], dens, where="post", color=NEUTRAL["train" if "train" in name else "test"], label=name)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("events in the session (log scale)")
ax.set_ylabel("density (fraction per event)")
ax.set_title("Distribution of session length")
ax.legend()
show("02_tamanho_sessoes")

qs = [0.25, 0.5, 0.75, 0.9, 0.99]
qtab = pl.DataFrame({
    "quantile": [f"p{int(q * 100)}" for q in qs],
    "events (train)": np.quantile(train_len, qs).round(0),
    "events (test)": np.quantile(test_len, qs).round(0),
    "duration in days (train)": (np.quantile(sess["dur_min"].to_numpy(), qs) / 1440).round(2),
})
display(qtab)

# %% [markdown]
# **Reading.** The training median is 6 events per session; in the test, because of truncation, it is 2.
# At least a quarter of test sessions show **a single event**. Duration is surprising: the median session lasts ~2 days
# and the p75 almost 13. A "session" here looks more like an **anonymous user over the period** than a visit;
# purchase intent builds up over several days, which favors frequency signals over order signals.

# %% [markdown]
# ### 3.4 Item popularity: long tail
#
# *Question:* how concentrated is demand? It decides whether "most popular" is a reasonable
# fill and how much the catalog can be pruned in the co-visitation matrices.

# %%
with step("popularity"):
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
    ax.plot(x, y, color=COLORS[t], label=f"{t}: {fmt_int(n)} items, top 1% = {fmt_pct(top1)} of events")
ax.set_xscale("log")
ax.axvline(0.01, color="#bbbbbb", lw=1, ls="--")
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{100 * v:g}%".replace(".", ",")))
ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
ax.set_xlim(1e-4, 1)
ax.set_xlabel("fraction of items, from most to least popular (log scale)")
ax.set_ylabel("cumulative fraction of events")
ax.set_title("Demand concentration by event type")
ax.legend(loc="upper left")
show("03_popularidade")

# %% [markdown]
# **Reading.** 1% of items holds 30–39% of events, a long but not extreme tail. That justifies pruning the
# catalog in the co-visitation matrices, and also warns that global popularity alone does not personalize
# anything: section 5 confirms it almost never hits.

# %% [markdown]
# ### 3.5 Distribution over time
#
# *Question:* is there seasonality or a regime change between train and test? It validates (or not)
# using the last week of training as validation.

# %%
with step("time series"):
    # aggregate train and test separately: concatenating them would copy ~3 GB just for a group_by
    berlin = pl.from_epoch("ts", time_unit="s").dt.replace_time_zone("UTC").dt.convert_time_zone("Europe/Berlin")
    daily = (
        pl.concat([df.group_by(berlin.dt.date().alias("day"), "type").len() for df in (train, test)])
        .group_by("day", "type").agg(pl.col("len").sum())
        .sort("day", "type")
    )
    hourly = (
        train.group_by(berlin.dt.weekday().alias("weekday_name"), berlin.dt.hour().alias("hour")).len()
        .sort("weekday_name", "hour")
    )
    test_start = test.select(berlin.min().dt.date()).item()   # same date convention (Berlin) as the chart

fig, axes = plt.subplots(3, 1, figsize=(11, 6.6), sharex=True)
for ax, t in zip(axes, TYPES):
    d = daily.filter(pl.col("type") == TYPE2ID[t])
    ax.plot(d["day"], d["len"], color=COLORS[t], marker="o", ms=3)
    ax.axvspan(test_start, d["day"].max(), color="#f2f2f2", zorder=0)
    ax.set_ylabel(t)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(fmt_human))
    ax.set_ylim(bottom=0)
import matplotlib.dates as mdates
axes[-1].xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.SU))
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("Sun %d/%m"))   # ticks always fall on Sundays
axes[0].set_title("Events per day (Berlin time); marks on Sundays; gray area = test.jsonl (truncated sessions)")
plt.tight_layout()
show("04_eventos_por_dia")

grid = np.zeros((7, 24))
for r in hourly.iter_rows(named=True):
    grid[r["weekday_name"] - 1, r["hour"]] = r["len"]
fig, ax = plt.subplots(figsize=(11, 3.2))
im = ax.imshow(grid / grid.sum(), aspect="auto", cmap="Blues")
ax.set_yticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
ax.set_xticks(range(0, 24, 2))
ax.set_xlabel("hour of day (Berlin)")
ax.grid(False)
ax.set_title("When people buy: fraction of training events by weekday and hour")
fig.colorbar(im, ax=ax, format=mticker.PercentFormatter(1.0, decimals=1), shrink=0.9)
show("05_heatmap_hora")

# %% [markdown]
# **Reading.** Volume is stable over the four weeks, with peaks on **Sundays** (14, 21 and 28/08) and a peak of orders
# on Tuesday 09/08 (possibly a promotion). By hour, the peak is between 8 pm and 10 pm, stronger on Sunday.
# There is no visible regime change, which supports using the last week of training as validation.
# The drop in the test period is an artifact of session truncation, not a drop in demand.

# %% [markdown]
# ### 3.6 Behavior within the session: does history predict the future?
#
# *Question:* how many carts and orders are of items the person **had already seen** in the same session?
# If the answer is "most", the session history is the strongest candidate, and the baseline should start there.

# %%
with step("in-session behavior"):
    sample = train.filter(pl.col("session") % 4 == 0)  # 25% of sessions, deterministic sample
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
| Metric (sample of 25% of training sessions) | Value |
|---|---|
| Events whose `aid` already appeared earlier in the same session | **{fmt_pct(revisit)}** |
| Carted items that were clicked before (or in the same second) | **{fmt_pct(cart_after_click)}** |
| Ordered items that were in the cart before (or in the same second) | **{fmt_pct(order_after_cart)}** |
| Ordered items with some click or cart strictly before the order | **{fmt_pct(order_after_any)}** |
"""))
del sess
_ = gc.collect()

# %% [markdown]
# **Reading.** This is the finding that guides the baseline: **91% of ordered items were already in the cart** and
# **80% of carted items had been clicked before** in the same session; 38% of all events revisit an item.
# The session history is the strongest candidate for carts and orders.

# %% [markdown]
# ## 4. Local validation faithful to the official protocol
#
# The Kaggle test was generated by the organizers' public script
# ([`otto-de/recsys-dataset/src/testset.py`](https://github.com/otto-de/recsys-dataset/blob/main/src/testset.py)).
# I reproduce the same logic, vectorized in polars, on the last week of training:
#
# 1. `split_ts = max(ts) − 7 dias`.
# 2. Sessions whose **first** event is after `split_ts` go to validation; the others stay in local training,
#    cut at `ts < split_ts` and kept only if they have ≥ 2 events.
# 3. In validation, I remove items that do not appear in local training and drop sessions with < 2 events.
# 4. For each validation session I draw a cut `c ∈ [1, n−1]` (uniform, fixed seed).
#    Events `[0, c)` are visible; labels come from events `[c, n)`:
#    **clicks** = first click after the cut; **carts/orders** = set of all carts/orders after the cut.
#
# The only known difference: I work with `ts` in seconds, the script in milliseconds.
# Events less than 1 s from the `split_ts` boundary may fall on the other side; the effect is negligible over a week.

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

    # the position is computed before the join: row order after a join is not guaranteed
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


with step("time split + labels"):
    local_train, local_val_full, split_ts = temporal_split(train, TEST_DAYS)
    local_val, local_labels, local_cuts = truncate_and_label(local_val_full, SEED)

display(pl.DataFrame({
    "set": ["local training", "validation (full sessions)", "validation (visible)"],
    "sessions": [local_train["session"].n_unique(), local_val_full["session"].n_unique(), local_val["session"].n_unique()],
    "events": [local_train.height, local_val_full.height, local_val.height],
}))
display(local_labels.group_by("type").agg(
    sessoes_com_rotulo=pl.len(), labels_=pl.col("gt").list.len().sum(),
    denominador=pl.col("gt").list.len().clip(upper_bound=K).sum(),
).sort("type"))

# %% [markdown]
# **Reading.** Validation has 1.78 M sessions, the same order as the Kaggle test (1.67 M). The denominators show the real weight
# of each objective: 1.74 M click labels against 567 thousand carts and 310 thousand orders.

# %% [markdown]
# ### 4.1 Do the labels match the official implementation?
#
# I transcribe the organizers' `ground_truth` function in pure Python (it walks the session backwards)
# and compare it, session by session, with the vectorized version, using the same cuts, on 3,000 random sessions.

# %%
def reference_labels(events: list[tuple[int, int]], cut: int) -> dict:
    """Logic of src/labels.py + split_events from the official repository. events = [(aid, type), ...]."""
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
    labels_at = labels_at[::-1][:-1]           # labels of event i = what comes after it
    return labels_at[cut - 1]                  # the last visible event is the one at index cut-1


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
assert mismatches == 0, f"{mismatches} mismatched labels"
print(f"OK: labels identical to the reference implementation on {fmt_int(len(check_ids))} sessions.")

# %% [markdown]
# ### 4.2 The metric, vectorized, and tested against the reference
#
# The metric has to run in seconds over ~1.8 M sessions, to allow fast iteration.
# I implement it in polars (`list.set_intersection`) and compare it with the logic of the organizers' `evaluate.py`
# on synthetic data with edge cases: lists with more than 20 items, repeated predictions, sessions without predictions.

# %%
def recall_at_k(preds: pl.DataFrame, labels: pl.DataFrame, k: int = K, truncate: bool = True) -> dict:
    """preds: session, type, pred (list) · labels: session, type, gt (list). Returns recall by type and the score.

    truncate=False is only for the theoretical ceiling: uses the whole list, but caps hits at k,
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
    """Logic of src/evaluate.py (organizers) in pure Python."""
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
        if rng.random() < 0.9:  # 10% without prediction
            toy_preds[(sid, t)] = rng.integers(0, 60, int(rng.integers(0, 35))).tolist()

to_df = lambda d, col: pl.DataFrame(
    {"session": [s for s, _ in d], "type": [t for _, t in d], col: [list(v) for v in d.values()]},
    schema={"session": pl.Int32, "type": pl.Utf8, col: pl.List(pl.Int32)},
)
ours = recall_at_k(to_df(toy_preds, "pred"), to_df(toy_labels, "gt"))
ref = reference_recall(toy_preds, toy_labels)
assert all(abs(ours[m] - ref[m]) < 1e-12 for m in ref), (ours, ref)
print("OK: vectorized metric = reference:", {m: round(v, 4) for m, v in ours.items()})

# %% [markdown]
# ## 5. Baselines
#
# All variants produce 20 items per session-type pair and are evaluated on the same local validation.
#
# | Variant | Idea | Why test it |
# |---|---|---|
# | **B0: popularity** | the 20 most frequent items of each type in the validation week | floor: what you get with no personalization |
# | **B1: history by recency** | session items, most recent first; filled with B0 | isolates the value of history (see 3.6) |
# | **B2: weighted history** | clicks: recency; carts/orders: sum of recency weight × type weight (click 1, cart 6, order 3); filled with B0 | treats clicks as *next-item* and carts/orders as a *set*, as the rubric asks |
# | **History coverage** | hits every label that appears anywhere in the visible history (no limit of 20) | ceiling of the "history" part of B1/B2: how much can still be gained by reordering, and how much needs candidates from outside the session |
#
# Popularity uses only the **visible** events of validation sessions, never the labels.
# On Kaggle, the whole `test.jsonl` is available at inference, so it is the same scenario.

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
    # recency weight from 2^0.1 − 1 ≈ 0.07 (first event) to 1 (last), as in the public reference notebooks
    rec_w = (2.0 ** (0.1 + 0.9 * pos / (n - 1).clip(lower_bound=1))) - 1.0
    return visible.with_columns(pos=pos, rec_w=rec_w)


def rank_history(ev: pl.DataFrame, by: str) -> pl.DataFrame:
    """One ordered list of aids per session. by='recency' or 'weighted'."""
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
    """'Oracle' prediction: the whole history, not cut at 20. Measures coverage, it is not a valid submission."""
    hist = visible.group_by("session").agg(pred=pl.col("aid").unique())
    return pl.concat([hist.with_columns(type=pl.lit(t)) for t in TYPES]).select("session", "type", "pred")


results = []
for variant, label in [("B0", "B0 · popularity"), ("B1", "B1 · history by recency"), ("B2", "B2 · weighted history")]:
    with step(f"baseline {variant}"):
        preds = predict(local_val, variant)
        assert preds.group_by("session", "type").len()["len"].max() == 1
        assert preds["pred"].list.len().max() <= K
        results.append({"variant": label, **recall_at_k(preds, local_labels)})
        if variant == "B2":
            preds_b2 = preds
with step("history ceiling"):
    results.append({"variant": "History coverage (ceiling of B1/B2 without the fill)",
                    **recall_at_k(history_ceiling(local_val), local_labels, truncate=False)})

res = pl.DataFrame(results).rename({"score": "weighted score"})
display(res.with_columns(pl.exclude("variant").round(4)))

# %% [markdown]
# **Reading.**
#
# - **Popularity alone does not work (0.011).** With 1.86 M items, a global list of 20 almost never hits.
# - **History explains almost everything (B1 = 0.472).** As expected after section 3.6.
# - **Weighting by type helps where the rubric weighs most.** B2 gains +1.7 points in orders and +0.1 in carts.
#   Clicks does not change, since it uses the same recency order. The score goes to **0.4829**.
# - **B2 is already close to the history ceiling.** Coverage (every label present anywhere in the visible history)
#   gives 0.4842, only 0.13 points above. Reordering history yields nothing more.
#   The next gain can only come from **candidates outside the session**.

# %% [markdown]
# ### 5.1 Contribution of each type to the score
#
# The score is additive: `0.1·R_clicks + 0.3·R_carts + 0.6·R_orders`. Breaking it down shows where each gain comes from.

# %%
fig, ax = plt.subplots(figsize=(10, 3.6))
names = res["variant"].to_list()
left = np.zeros(len(names))
for t in TYPES:
    contrib = (res[t] * WEIGHTS[t]).to_numpy()
    ax.barh(names, contrib, left=left, color=COLORS[t], height=0.6, label=f"{t} (weight {WEIGHTS[t]:.0%})",
            edgecolor="white", linewidth=2)
    left += contrib
for i, total in enumerate(left):
    ax.text(total + 0.005, i, f"{total:.4f}", va="center", color=INK)
ax.invert_yaxis()
ax.set_xlim(0, left.max() * 1.15)
ax.set_xlabel("contribution to the weighted score")
ax.set_title("Weighted Recall@20 on local validation, by type")
ax.legend(ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.22))
ax.grid(axis="y", visible=False)
show("06_baselines")

# %% [markdown]
# ### 5.2 Where B2 fails: recall by length of visible history
#
# If recall drops for short sessions, the next step is to generate candidates **outside** the session
# (co-visitation), exactly where history runs out.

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
    by_bucket.append({"visible history": name, "sessions": ids.height, **r})
by_bucket = pl.DataFrame(by_bucket)

fig, ax = plt.subplots(figsize=(10, 3.8))
xs = np.arange(len(buckets))
for t in TYPES:
    ys = by_bucket[t].to_numpy()
    ax.plot(xs, ys, color=COLORS[t], marker="o", ms=7, label=t)
ax.set_xticks(xs, [f"{b}\n({fmt_int(n)} sessions)" for b, n in zip(by_bucket["visible history"], by_bucket["sessions"])])
ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
ax.set_ylim(0, 1)
ax.set_xlabel("visible events in the validation session")
ax.set_ylabel("Recall@20")
ax.set_title("B2: recall by history length")
ax.legend(ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.3))
show("07_recall_por_tamanho")
display(by_bucket.with_columns(pl.col(TYPES + ["score"]).round(4)))

# %% [markdown]
# **Reading.** Sessions with a single visible event are 45% of validation and have the worst score (0.35). That is where history
# simply does not exist. **Cart recall falls** as history grows (from 36% to 25%), while order recall rises:
# long sessions add to cart many new items that the history does not contain. Both failures point to the same remedy,
# a candidate generator based on item co-occurrence.

# %% [markdown]
# ## 6. B2 submission on the real test.jsonl
#
# Same code, now with the official `test.jsonl`. The file stays in the notebook output;
# the competition has closed, but Kaggle still accepts *late submissions* to get the public and private scores.

# %%
with step("B2 submission"):
    sub_preds = predict(test, "B2")
    submission = sub_preds.select(
        session_type=pl.format("{}_{}", "session", "type"),
        labels=pl.col("pred").cast(pl.List(pl.Utf8)).list.join(" "),
    )
    submission.write_csv(WORK_DIR / "submission.csv")

expected_rows = test["session"].n_unique() * 3
assert submission.height == expected_rows, (submission.height, expected_rows)
print(f"submission.csv: {fmt_int(submission.height)} rows (= 3 × {fmt_int(expected_rows // 3)} sessions)")
submission.head(6)

# %% [markdown]
# ## 7. Custo computacional

# %%
display(pl.DataFrame(STEP_LOG))
print(f"Total measured time: {sum(s['seconds'] for s in STEP_LOG) / 60:,.1f} min · "
      f"peak RSS observed: {max(s['rss_gb'] for s in STEP_LOG):,.1f} GB")

# %%
import json

RESULTS.update({
    "versions": {"python": platform.python_version(), "polars": pl.__version__, "numpy": np.__version__},
    "machine": {"cpus": os.cpu_count(), "ram_gb": round(psutil.virtual_memory().total / 1e9, 1)},
    "quality": qr.to_dicts(),
    "duplicates_10pct_sample": dup,
    "overview": [{k: str(v) for k, v in r.items()} for r in ov.to_dicts()],
    "cold_test_items": {"items": cold_items, "events": cold_events},
    "type_share": {TYPES[r["type"]]: r["share"] for r in type_share.to_dicts()},
    "session_funnel": funnel,
    "session_quantiles": qtab.to_dicts(),
    "top1pct_item_share": {t: v[3] for t, v in pop_curves.items()},
    "behavior": {"revisit": revisit, "cart_after_click": cart_after_click,
                      "order_after_cart": order_after_cart, "order_after_any": order_after_any},
    "split": {"split_ts": int(split_ts),
              "local_training_sessions": local_train["session"].n_unique(),
              "validation_sessions": local_val["session"].n_unique()},
    "labels_": local_labels.group_by("type").agg(n=pl.len(), denom=pl.col("gt").list.len().clip(upper_bound=K).sum()).to_dicts(),
    "baselines": res.to_dicts(),
    "b2_by_length": by_bucket.to_dicts(),
    "cost": STEP_LOG,
})
(WORK_DIR / "results.json").write_text(json.dumps(RESULTS, indent=2, ensure_ascii=False, default=str))
print("results.json and figures/*.png saved in", WORK_DIR)

# %% [markdown]
# ## 8. Conclusions and next steps
#
# **What this notebook establishes**
#
# | | |
# |---|---|
# | Data pipeline | JSON 11.3 GB → Parquet 1.66 GB in 5–10 min, 2.8 GB in memory; reusable as notebook output |
# | Validation | time split and labels identical to the official protocol, checked against a reference reimplementation |
# | Metric | vectorized weighted Recall@20 (seconds for 1.8 M sessions), checked against the logic of `evaluate.py` |
# | Baseline | **B2 = 0.4829** on local validation (clicks 0.326 · carts 0.312 · orders 0.594) |
# | Cost | 10–15 min of CPU (4 cores, varies with the machine), peak of ~21 GB of RAM |
#
# **What the data says**
#
# 1. The score is decided by carts and orders, and purchase intent is very repetitive: 91% of orders were already in the cart.
# 2. So a history-only baseline already reaches 0.48, and weighting by type helps exactly in orders, the type with weight 0.6.
# 3. History is exhausted: B2 is 0.13 points from the maximum coverage of history.
# 4. The failures are in one-event sessions (45% of validation) and in carts of long sessions. In both, the right item is not in the history.
#
# **Next steps**
#
# - **V1: co-visitation matrices** (click→click weighted by time, cart/order→cart/order weighted by type, buy→buy),
#   completing the history with neighbors of the session items instead of global popularity. It is the direct remedy for finding 4.
# - Measure **candidate recall** (e.g. @50, @100) separately from ordering, already thinking of the V2 ranker.
# - Optional: send `submission.csv` as a *late submission* to get the official score and check correlation with local validation.

