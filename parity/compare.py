"""Compare two neighbor tables whose weights are sums of decimals.

The order of a float32 sum changes its last digit, so neighbors with equal weight may swap places,
also across the cut. Anything beyond that is a real difference.
"""

import polars as pl
from polars.testing import assert_frame_equal

RELATIVE_TOLERANCE = 1e-5


def assert_same_neighbors(ours: pl.DataFrame, original: pl.DataFrame, limit: int) -> None:
    """Tables of `aid_x`, `aid_y`, `w` and `rank`, sorted by item and rank, `limit` neighbors at most."""
    assert_frame_equal(
        ours.select("aid_x", "rank", "w"), original.select("aid_x", "rank", "w"), rel_tol=RELATIVE_TOLERANCE
    )
    pairs = ours.join(original, on=["aid_x", "aid_y"], how="inner", suffix="_original")
    changed = pairs.filter(~_close("w", "w_original"))
    assert changed.is_empty(), f"pairs with another weight:\n{changed}"
    for side, other in ((ours, original), (original, ours)):
        alone = side.join(other, on=["aid_x", "aid_y"], how="anti")
        sizes = side.group_by("aid_x").agg(cut=pl.col("w").min(), size=pl.len())
        full = sizes.filter(pl.col("size") == limit)
        above_cut = alone.join(full, on="aid_x", how="left").filter(
            pl.col("cut").is_null() | ~_close("w", "cut")
        )
        assert above_cut.is_empty(), f"neighbors on one side only, above the cut:\n{above_cut}"


def _close(left: str, right: str) -> pl.Expr:
    return (pl.col(left) - pl.col(right)).abs() <= RELATIVE_TOLERANCE * pl.col(right).abs()
