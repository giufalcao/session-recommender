# session-recommender

**From notebooks to a production-ready package:** a session-based recommender for e-commerce with three targets (clicks, carts and
orders), built on the data of the Kaggle [OTTO](https://www.kaggle.com/competitions/otto-recommender-system) competition.

"Production-ready" means: a tested package, validated configuration, an API, a container, versioned publishing and an A/B test.
**There is no deployed server and no real traffic.** What is missing is listed in [Limits and next steps](#limits-and-next-steps).

## Contents

1. [The problem](#the-problem)
2. [Results](#results)
3. [From notebook to package](#from-notebook-to-package)
4. [Architecture](#architecture)
5. [How to run](#how-to-run)
6. [Parity with the notebooks](#parity-with-the-notebooks)
7. [A/B test and publishing](#ab-test-and-publishing)
8. [Decisions](#decisions)
9. [Scaling](#scaling)
10. [Limits and next steps](#limits-and-next-steps)
11. [Data and license](#data-and-license)

## The problem

Given the events of a session (clicks, adds to cart, orders), predict 20 items for each type of event that comes next. The training
data has 216.7 million events, 12.9 million sessions and 1.86 million items, from four weeks of 2022.

Metric: weighted Recall@20 (0.10 clicks + 0.30 carts + 0.60 orders). Local validation holds out the last week of the training data,
with the same truncation and labeling protocol as the [official script](https://github.com/otto-de/recsys-dataset/blob/main/src/testset.py)
(1,783,737 sessions). The rankers train on one half of validation and are measured on the other (891,524 sessions). Nothing was
submitted to Kaggle.

## Results

| Version | What changed | Full validation | Evaluation half | In the package |
|---|---|---|---|---|
| Baseline (B2) | session history by recency and type + popular items | 0.4829 | 0.4831 | no |
| V1 | + 3 co-visitation matrices and rules | 0.5638 | not measured | yes |
| V1.1 | + a buy-forward matrix and a 1 h decay on clicks | 0.5670 | 0.5678 | yes |
| V2 | + one LightGBM `lambdarank` ranker per type, 30 features | not applicable | 0.5754 | yes |
| V2.1 | + 14 item conversion and session × item features | not applicable | **0.5790** | **no**, notebook 05 only |

Gains with 95% intervals (paired bootstrap): V1.1 over V1, +0.0031 (+0.0029 to +0.0034); V2 over V1.1, +0.0076
(+0.0070 to +0.0081); V2.1 over V2, +0.0035 (+0.0031 to +0.0039), repeated with three seeds.

![Recall@20 by variant in notebook 01](assets/06_baselines.png)

## From notebook to package

| In the notebook | In the package | Where to look |
|---|---|---|
| cells run in sequence | one command per step | [`cli.py`](src/session_recommender/cli.py) |
| parameters at the top of the code | YAML validated with Pydantic v2 (some are still in the code) | [`configs/`](configs/), [`config.py`](src/session_recommender/config.py) |
| tables with no contract | schema checked on the way in and out | [`schema.py`](src/session_recommender/schema.py) |
| "the score went up" | approval only if the whole interval of the gain is above zero | [`evaluate.py`](src/session_recommender/evaluate.py) |
| "it works in my notebook" | tests, and parity on the real data | [`tests/`](tests/), [`parity/`](parity/) |
| loose parquet files | a published version that can be rolled back | [`store.py`](src/session_recommender/store.py) |
| batch prediction | the same `recommend` function in batch and in the API | [`recommend.py`](src/session_recommender/recommend.py), [`api.py`](src/session_recommender/api.py) |
| adopt the best score | an A/B test with its rule written in advance | [`experiment.py`](src/session_recommender/experiment.py) |

The five notebooks, in the order the model evolved. Their text and code are in English; the outputs saved in the executed
versions, including chart labels, are from the original runs and are still in Portuguese.

| Step | Score | What it taught | Why it led to the next |
|---|---|---|---|
| [01 · EDA and baseline](notebooks/executados/01_eda_baseline.ipynb) | 0.4829 | popularity alone scores 0.011; session history does almost all the work | history tops out at 0.484: items from outside the session were missing |
| [02 · V1, co-visitation](notebooks/executados/02_covisitation.ipynb) | 0.5638 | the largest gain is in one-event sessions (0.352 → 0.516) | several choices in the matrices had not been tested |
| [03 · V1.1, ablations](notebooks/executados/03_ablacoes.ipynb) | 0.5670 | a new candidate source pays more than tuning an existing one | 40 neighbors hurt the rules but raise the ceiling: ordering was the missing piece |
| [04 · V2, ranker](notebooks/executados/04_ranker.ipynb) | 0.5754 on the evaluation half (V1.1: 0.5678) | for carts and orders, the signal is in when the item was seen | the largest gap to the ceiling was in orders: worth telling the model which items convert |
| [05 · V2.1, conversion](notebooks/executados/05_conversao.ipynb) | 0.5790 on the evaluation half | past item conversion helps carts and orders; the new session × item signals alone do not | the remaining gap is in orders (0.017) and carts (0.015): better candidates are needed |

**The four ablations of notebook 03**, with the decision rule written in advance (the 95% interval of the gain entirely above zero):

| Change | Gain over V1 | Decision | What stayed |
|---|---|---|---|
| "viewed X, then bought Y" matrix | +0.0030 | adopted | the largest contribution, for ~1.5 min of compute |
| 1 h decay on clicks | +0.0001 | adopted | passes the rule, but the effect is tiny |
| Duplicates handled as in the reference | −0.0018 | **rejected** | our rule is better |
| 40 neighbors instead of 15–20 | −0.0007 | **rejected** for the rules | raised the ceiling with 100 candidates from 0.611 to 0.633, so the ranker uses it |

**The features of notebook 05**, measured against V2. The rule, also written in advance, applied to V2.1: interval above zero, and a
gain in carts and orders with all three seeds.

| Group | carts | orders | What stayed |
|---|---|---|---|
| A · item conversion in earlier weeks | +0.0037 | +0.0027 | almost all the gain in carts and orders |
| B · session × item (dwell, visits, last type) | +0.0003 | −0.0002 | intervals cross zero |
| **V2.1 · A + B** | +0.0038 | +0.0029 | adopted; in clicks, +0.0070, without separating A from B and with one seed only |

For carts and orders, a version with group A alone would be simpler and score almost the same.

![Gain of the conversion features](assets/v21_01_ganhos.png)

**A bug that got past the checks.** The first run of notebooks 02 to 04 built the matrices only from sessions with 30 events or
more, because of an unsigned integer subtraction. V1 scored 0.5534, about 0.011 below the
[public reference](https://www.kaggle.com/code/cdeotte/candidate-rerank-model-lb-0-575) (0.5647). Once fixed, it scores 0.5638. The
decisions from the ablations and the ranker were the same in both runs. The notebook sources are in [`notebooks/`](notebooks/) and
the executed runs, with charts, in [`notebooks/executados/`](notebooks/executados/).

## Architecture

```mermaid
flowchart TD
    A["Session events<br/>216.7 M in training"] --> B["ingest<br/>JSON in blocks → Parquet"]
    B --> C["split<br/>last week, official protocol"]
    C --> D["build<br/>co-visitation matrices + popular items"]
    D --> E["train<br/>ranker, V2 only"]
    D --> F["evaluate<br/>does it beat the reference?"]
    E --> F
    F -->|approved| G["publish<br/>a person decides"]
    G --> H["serve<br/>API with A/B split"]
    H --> I["analyze<br/>adopt or keep"]
```

| Module in `src/session_recommender/` | Responsibility |
|---|---|
| `ingest.py`, `split.py` | read the raw file, hold out validation and labels |
| `covisitation.py`, `candidates.py` | matrices and candidate lists |
| `features.py`, `ranker.py` | features and LightGBM for V2 |
| `recommend.py` | the recommendation, used by batch and by the API |
| `evaluate.py` | Recall@20 and paired bootstrap |
| `store.py` | artifacts, versions and publishing |
| `api.py`, `experiment.py`, `replay.py` | service, A/B test and simulated traffic |
| `config.py`, `schema.py`, `cli.py` | contracts and command line |

The command line says **what to run**; the YAML says **which model**.

## How to run

You need [uv](https://docs.astral.sh/uv/) and the competition's `train.jsonl`.

```bash
uv sync
uv run pytest
```

The tests use synthetic data. On macOS, LightGBM needs `libomp` (`brew install libomp`).

From raw data to a live V1.1. With the real data, use a machine with more than 32 GB of memory: the package `build` reached 30.9 GB
([time and memory per command](#parity-with-the-notebooks)).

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

### In a container

The image runs any pipeline command and carries no data or models, which come in as volumes:

```bash
docker build --tag session-recommender .
scripts/smoke_test.sh session-recommender    # whole pipeline on made-up data, up to one API response
```

```bash
docker run --publish 8000:8000 --volume "$PWD/artifacts:/app/artifacts" session-recommender
```

On a network with its own certificate, pass the file to the build: `--secret id=ca,src=certificates.pem`.

The CI workflow is in [`.github/workflows/ci.yml`](.github/workflows/ci.yml) and is run by hand, from the Actions tab.

## Parity with the notebooks

On 2026-12-27 the package reproduced the notebook scores on the full `train.jsonl`, in a private Kaggle notebook (CPU, Python 3.13,
polars 1.35.2, LightGBM 4.6.0), with the code of commit 858a54b. The pass rule was written before the run. **All six numbers passed.**

Weighted Recall@20. The evaluation half is the one that did not train the ranker.

| Item | Notebook | Package | Rule | Result |
|---|---|---|---|---|
| Validation sessions | 1,783,737 | 1,783,737 | equal | passed |
| Evaluation half sessions | 891,524 | 891,524 | equal | passed |
| V1, full validation | 0.5638 | 0.56382 | equal to 4 places | passed |
| V1.1, full validation | 0.5670 | 0.56696 | equal to 4 places | passed |
| V1.1, evaluation half | 0.5678 | 0.56781 | equal to 4 places | passed |
| V2, evaluation half | 0.5754 | 0.57542 | within 0.0005 | passed |

Gains measured by the package, with 95% intervals (paired bootstrap): V1.1 over V1, +0.0031 (+0.0029 to +0.0034);
V2 over V1.1, +0.0076 (+0.0071 to +0.0081).

### Time and memory per step

Peak memory of each command's process.

| Command | Time | Peak memory |
|---|---|---|
| `ingest` | 4.6 min | 9.5 GB |
| `split` | 1.0 min | 13.5 GB |
| `build v1` | 19.1 min | 30.3 GB |
| `build v1_1` | 22.3 min | 30.8 GB |
| `build v2` | 23.1 min | **30.9 GB** |
| `train v2` | 13.1 min | 14.6 GB |
| `evaluate v1_1` | 6.0 min | 9.2 GB |
| `evaluate v2` | 24.0 min | 11.7 GB |
| **Total** | **1 h 53 min** | |

**Note:** `build` uses almost all the memory of the Kaggle machine. A slightly larger dataset would not fit.

### How to reproduce

`KAGGLE_USER=<user> ./parity/push.sh sample` uploads the package as a private dataset and compares, on a sample of 1 in every 100
sessions, the functions of the notebooks with those of the package. `full` runs the commands on the full data. The rule is in
[`parity/check.py`](parity/check.py).

- `uv.lock` installs newer polars and LightGBM than the run used. The newer polars splits the validation halves differently, so the
  evaluation half scores do not repeat with `uv sync`.
- Neighbors with the same weight may come out in a different order between runs: the result is not identical bit for bit.
- After the run, the comparison of tied neighbors was made stricter ([`parity/compare.py`](parity/compare.py)), and the sample
  passed again, 10 of 10 tests.

## A/B test and publishing

**The A/B test is simulated:** there are no real users.

`publish` refuses a version that did not beat its reference in the evaluation, and a model that is not the one evaluated. V2 enters
an A/B test against V1.1. The candidate I recommend is V2.1, but it is not in the package yet:

```bash
uv run session-recommender build configs/v2.yaml --scope validation
uv run session-recommender train v2
uv run session-recommender evaluate v2 --reference v1_1
uv run session-recommender build configs/v2.yaml --scope full
uv run session-recommender publish v2 --experiment configs/ab_v1_1_vs_v2.yaml
uv run session-recommender serve      # restart the API so it reads the experiment
uv run session-recommender replay     # in another terminal: simulated traffic
uv run session-recommender analyze
uv run session-recommender end-experiment --adopt   # or --keep-control
```

Simulated traffic checks that the split, the logging and the analysis work. It does not measure an effect on sales, because these
people never saw our lists.

## Decisions

**I would publish V1.1 (co-visitation + rules) first**, and test the V2.1 ranker against it in an A/B test. V1.1 brings about 88% of
the total gain over the baseline (+0.085 of +0.096, on the same 891,524 sessions), needs a single pipeline, and its rules are easy to
trace. The ranker is clearly better offline, but nothing shows yet that the difference pays for a second pipeline.

I revisited this choice with the corrected numbers. The order did not change, but the test candidate became V2.1: it gains +0.011
over V1.1, against +0.008 for V2, with the same structure.

### What each model delivers and what it costs

| | B2 · history | V1.1 · rules | V2 · ranker | V2.1 · ranker + conversion |
|---|---|---|---|---|
| Recall@20, evaluation half | 0.4831 | 0.5678 | 0.5754 | **0.5790** |
| Preparing | count popular items | ~21 min: 4 matrices | V1.1 + ~13 min of features and training | V1.1 + ~16 min |
| Predicting, per 1 million sessions | ~14 s | ~84 s | ~25 min (includes the V1.1 list) | not measured separately |
| One session at a time, p50 / p95 | 2.4 / 3.1 ms | 15.8 / 18.1 ms | 57.6 / 67.2 ms | not measured |
| Artifacts loaded | popular lists | 1.15 GB of matrices | 2.18 GB of matrices + ~0.02 GB | those of V2 + item conversion table |
| What to maintain | one popular list | 4 matrices and the rules | all of V1.1, 30 features and 3 models | all of V2 and 14 more features |

- **Batch times** come from 4 Kaggle CPUs, normalized from runs of 0.9 to 1.8 million sessions. They include some extra work, such as
  computing metrics.
- **Time per session is an approximation**, measured on 1,000 sessions, one at a time, with the matrices in memory. It includes no
  network and no concurrent requests. The lists matched the batch ones.
- **The V2 ranker is ~18× slower than the rules in batch, but ~4× per session.** The likely reason: in batch, the fixed cost of each
  query is spread over thousands of sessions. In the V2 batch, 71% of the measured time is LightGBM.
- **Artifact size is not service memory.** The peak of the whole process, with data loaded, was 26.9 GB in notebook 02, 25.7 in 03,
  18.6 in 04 and 21.4 in 05.

### Is the ranker's gain worth its cost?

Out of every 1,000 items the metric counts as relevant, how many more appear among the 20 recommendations (all on the evaluation half):

| Swap | clicks | carts | orders | Extra cost |
|---|---|---|---|---|
| B2 → V1.1 | +194 | +99 | +59 | building and refreshing the matrices |
| V1.1 → V2 | +12 | +12 | +5 | prediction ~18× slower in batch, training, 30 features |
| V2 → V2.1 | +7 | +4 | +3 | one item conversion table and 14 features |

The first swap pays for itself easily. The ranker's depend on volume: from V1.1 to V2.1 it is 7 more orders per 1,000, a lot for a
large store and little for a small one. There is also a cost the clock does not show: the ranker **does not replace** the rules. It
uses their list as a feature, so a mistake in the matrices hits both.

### The choice by scenario

| Scenario | Choice | Reason |
|---|---|---|
| First version or a small team | **V1.1** | most of the gain, easy to debug |
| Lists built in batch (email, nightly storefront) at high volume | **V2.1** | V2 takes ~25 min per million sessions; V2.1 should take a bit more, which fits a nightly job |
| Real-time answers | **V1.1** first | ~18 ms of compute at p95, against ~67 ms for V2. The ranker is not ruled out: it depends on the target and on measuring the API |
| Fallback if the matrices fail | **B2** | needs only the session history |

### Limitations and where each model fails

Score by number of visible events in the session, all four models on the evaluation half:

| Visible events | B2 | V1.1 | V2 | V2.1 |
|---|---|---|---|---|
| 1 | 0.348 | 0.522 | 0.532 | 0.535 |
| 2–3 | 0.476 | 0.596 | 0.605 | 0.609 |
| 4–7 | 0.485 | 0.572 | 0.582 | 0.586 |
| 8–15 | 0.495 | 0.548 | 0.559 | 0.562 |
| 16+ | 0.524 | 0.538 | 0.545 | 0.548 |

- **B2** only recommends what the person already saw and fills with popular items. It fails most in one-event sessions, 45% of the total.
- **V1.1** helps little in long sessions (+0.015 over B2 with 16 or more events): with 20 or more unique items, the rules only reorder
  the history.
- **V2 and V2.1** win at every length in the weighted score. They only order what the matrices bring: the candidate ceiling is 0.617,
  and V2.1 closes ~23% of the distance between V1.1 and it (V2, ~15%). They were trained on a sample, with no hyperparameter tuning.

Recall by type **and** length, on the same half (B2 / V1.1 / V2 / V2.1):

| Visible events | clicks | carts | orders |
|---|---|---|---|
| 1 | 0.271 / 0.524 / 0.526 / 0.533 | 0.354 / 0.521 / 0.531 / 0.535 | 0.357 / 0.522 / 0.533 / 0.536 |
| 2–3 | 0.357 / 0.541 / 0.558 / 0.565 | 0.369 / 0.508 / 0.519 / 0.524 | 0.549 / 0.650 / 0.656 / 0.660 |
| 4–7 | 0.377 / 0.517 / 0.538 / 0.545 | 0.315 / 0.422 / 0.436 / 0.439 | 0.588 / 0.657 / 0.662 / 0.666 |
| 8–15 | 0.396 / 0.481 / 0.508 / 0.514 | 0.277 / 0.346 / 0.360 / 0.363 | 0.621 / 0.660 / 0.666 / 0.669 |
| 16+ | 0.408 / 0.435 / 0.472 / 0.475 | 0.247 / 0.265 / 0.277 / 0.280 | 0.681 / 0.692 / 0.691 / 0.694 |

- **Carts in long sessions is everyone's weak spot**: the best result with 16 or more events is 0.280.
- **In orders of long sessions the ranker barely helps** (0.692 for V1.1, 0.691 for V2 and 0.694 for V2.1, with no confidence interval
  for this cut). It is the type that weighs most in the score, and there even B2 comes close.
- **The ranker's gain in clicks grows with history**: V2.1 gains +0.009 over V1.1 with 1 event and +0.039 with 16 or more.

**Limits of the evaluation, which apply to all of them:**

- The matrices and the popular list use visible events from **the evaluated week itself**, including events later than the session
  being predicted. That is the competition protocol; in real use that future does not exist, and the score may be lower.
- The same evaluation half was used to decide V2 and V2.1. The intervals are well away from zero, but a third sample, never used,
  would be cleaner evidence.
- Items that do not appear in training are removed from validation. Performance on **new products** was not measured, and
  co-visitation cannot recommend an item with no history.
- Recall measures whether the item the person chose was in the list. It does not measure whether the recommendation **caused** the purchase.
- It is one store, over five weeks of 2022, with no data about people: differences between customer groups cannot be assessed.

### Popularity bias

Measured on the lists of B2, V1.1 and V2 for the same 891,524 evaluation sessions; V2.1 was not measured. "Most popular" means the
18,556 items (1% of the catalog) with the most visible events in the week; they hold 42.2% of the events.

| | B2 | V1.1 | V2 |
|---|---|---|---|
| Recommendations going to the most popular 1% | 92% | 50% (clicks) · 49% (carts and orders) | 48% (clicks) · 45% (carts and orders) |
| Slots taken by the 20 most recommended items | 86% | 1.6% (clicks) · 2.9% (carts and orders) | 1.5% to 1.6% |
| Catalog that appears in some list, per type | 32% | 54% (clicks) · 52% (carts and orders) | 54% to 55% |

- **In B2, 86% of the slots are the same 20 items.** The score comes from history; the rest of the list is the same for almost everyone.
- **V1.1 reduces the bias a lot, and V2 a bit more.** Neither removes it: both still recommend the most popular 1% more than people
  interact with it. Since each recommendation generates new clicks, this can reinforce itself over time.

### What to watch after publishing

| Signal | Why it matters |
|---|---|
| Recall by type and session length, with next-day labels | the average hides drops in one-event sessions or in carts |
| Age of the matrices and share of seen items with no neighbor | a new catalog or a stale matrix takes down the rules and the ranker together |
| Share of slots filled with popular items | shows when the model has run out of candidates |
| Share of the most popular 1% and catalog coverage | detects popularity reinforcing itself |
| Feature distributions and the gap between ranker and V1.1 (ranker only) | detects a change in the data; if the gap vanishes, the ranker has no reason to exist |
| p95 latency and error rate | the only reference is compute time per session (~18 ms for V1.1, ~67 ms for V2), without network or load |

### What would change my mind

- **For the V2.1 ranker:** an A/B test with a gain in orders larger than the cost of keeping the second pipeline, and p95 latency
  within the target. The target and the minimum gain must be set before the test.
- **For the ranker without an A/B test:** a much larger offline gain. The conversion features raised the advantage from +0.008 to
  +0.011, which improves the candidate but does not change the order. I had not written down beforehand what gain would be enough; it
  is a judgment call.
- **Back to B2:** if, with matrices built from past data only, V1.1's advantage shrinks a lot.

**Still not measured:** latency with the API and concurrent requests, V2.1's time and popularity bias, matrices built from past data
only, new products and the causal effect on purchases.

### What I did not try

I did not try item embeddings or sequence models. Public solutions that went further on OTTO added embedding similarity to the
co-visitation candidates (the [3rd place one](https://github.com/cdeotte/Kaggle-OTTO-Comp) uses one XGBoost per target and ran on
20 CPUs, 256 GB of RAM and a GPU). That would be the next experiment: one more candidate source, judged by the candidate ceiling and
the same decision rule.

### What would decide it in a store

There is no data to claim a gain in sales. Before an A/B test, the smallest gain that pays for a second pipeline and the latency
target have to be set. On the cost side: each API replica loads the matrices (~2 GB for V2), and rebuilding a version takes ~20 min
on 4 CPUs.

## Scaling

A study from 2026-12-27. **Nothing in this section has been implemented or measured in Spark.** Today's volumes are measured; the
100 GB and 1 TB ones and the cluster sizes are estimates, to be tested.

### What we observed

| Measured | Value |
|---|---|
| Raw data (`train.jsonl`) | 11.3 GB, 216.7 million events |
| Events that enter the matrices (last 30 per session) | 114.6 million |
| Raw pairs per join with a 24 h window (upper bound) | 2.15 billion |
| Rows in the 4 matrices, with 40 neighbors (notebook run) | ~156 million |
| `build` of one version in the package | ~20 min, peak of 30.9 GB |
| Kaggle machine | 4 CPUs, 33.7 GB |

The bottleneck is joining the events of each session with each other. It is at the memory limit with 11 GB of input: **today's design
does not scale on one machine.** The 30-event cut limits each session to 900 pairs, so the cost grows linearly with the number of
sessions, not with its square.

### Before any cluster

1. **One join for several matrices.** `clicks` and `carts_orders` use the same events and the same window; `buy_forward` is a subset
   of them. Today each matrix redoes the join.
2. **Reuse matrices across versions.** V1, V1.1 and V2 recompute identical configurations.
3. **Write each partition to disk** and use more item partitions (6 today; the notebook used 12).

### How to partition

| Layer | Content | Partition | Layout within the partition |
|---|---|---|---|
| Raw | events as they arrive | event date | none |
| Events | typed and validated (Parquet or Delta) | event date | by `session_id` |
| Matrices | `item_id, neighbor_id, weight, rank` | matrix and version | by `item_id` |

- **Do not partition by `session_id` or `item_id`:** there are millions of values and it would create millions of small files. Use
  them for clustering or bucketing.
- **Files of 128 MB to 1 GB.**
- **Careful with daily processing.** In OTTO, a session is one person's history over weeks. Adding votes day by day would count the
  same pair twice and get the last-30-events cut wrong. Start by recomputing the whole window; move to incremental only if the cost
  demands it, comparing against the full computation.

### How to run it in Spark

```python
events = spark.read.table("events").where(col("event_date").between(start, end))
tail = events.withColumn("from_end", row_number().over(by_session_newest_first)).where("from_end <= 30")
pairs = tail.repartition(n, "session_id").alias("a").join(tail.alias("b"), "session_id").where(pair_condition)
votes = pairs.groupBy("session_id", "item_id", "neighbor_id").agg(max("weight"))  # one vote per session
scores = votes.groupBy("item_id", "neighbor_id").agg(sum("weight"))
matrix = scores.withColumn("rank", row_number().over(by_item_weight_then_neighbor)).where("rank <= 40")
```

- Turn on Adaptive Query Execution, with skew join handling.
- Aim for shuffle partitions of 128 to 256 MB.
- Very popular items concentrate rows in the top-40 cut: measure the skew and, if needed, cut in two stages.
- Break ties by `neighbor_id`, as today, and **prove parity with the package** with the same rule as [`parity/compare.py`](parity/compare.py).

### Cluster size on AWS (estimate)

EMR or Databricks. Local NVMe disk (the `r6id` family) helps the shuffle.

| Raw input | Pairs per join | Starting recommendation |
|---|---|---|
| 11 GB (today) | 2 billion | **no Spark**: one `r6i.4xlarge` (16 vCPU, 128 GB) with the current package |
| ~30 GB | ~6 billion | still one machine, `r6i.8xlarge` (32 vCPU, 256 GB); Spark if the window is going to grow |
| ~100 GB | ~19 billion | Spark: 4 to 8 `r6id.4xlarge` (16 vCPU, 128 GB, NVMe), driver `r6i.2xlarge` |
| ~1 TB | ~190 billion | Spark: 16 to 32 `r6id.4xlarge`, with autoscaling and thousands of partitions |

The pair count assumes today's session profile. Price and time are not here because they were not measured: run 10 GB and 100 GB,
measure shuffle, disk and time, then extrapolate.

### Serving store

Today the API loads the whole matrices into memory (about 2 GB), and each replica keeps its own copy. This grows with the catalog.

- **Publish to a key-value store** (DynamoDB, for example): key `version + item_id`, value with the neighbors from the four matrices.
  That is about 1.86 million items.
- **Each request reads only the session's items** (up to 30), in one batch read.
- **Switching versions** moves a pointer, as `publish` already does with files; the previous version stays for rollback.
- **Ranker features** (item popularity and conversion) go to the same store, so training and serving read the same source.

### Suggested order

1. Measure the peak per matrix.
2. Shared join and per-partition writes, repeating the parity run.
3. Serving store for the API.
4. Spark, only when volume or window ask for it, with parity against the package.

## Limits and next steps

**Before a real deploy**

- No server, real traffic, authentication or rate limit. The API should sit behind a gateway.
- Latency with the API and concurrent requests was not measured.
- Artifact folders are created with mode 0700. On Linux, run the container as the same user (`--user`).
- A failure to write the exposure log fails the API response.
- Some parameters that change the model are fixed in the code, such as the 30-event session tail.
- The ranker trains with the validation matrices and serves with the full ones; the effect was not measured.

**Later**

- Bring V2.1 into the package.
- Implement what is in [Scaling](#scaling).

## Data and license

- Data: [OTTO recsys-dataset](https://github.com/otto-de/recsys-dataset), CC BY 4.0 license. It is not in the repository.
- Download: `kaggle datasets download -d otto/recsys-dataset`.
- Code: [Apache 2.0](LICENSE).
