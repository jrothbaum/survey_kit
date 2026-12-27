"""
Joins keep the first table's row order, and give the same rows in the same
order each time, on polars' streaming engine too (the default from Polars 2,
which doesn't keep it unless told to). Draws are assigned by row, so without
this the same seed gives different imputations.
"""

import os

#   (before polars is imported)
os.environ["POLARS_ENGINE_AFFINITY"] = "streaming"

import numpy as np
import polars as pl

from survey_kit.utilities.dataframe import join_list, join_wrapper
from survey_kit.utilities.random import RandomNumberGenerator, set_seed

set_seed(20261227)
n = 200_000
rng = RandomNumberGenerator()
left = pl.DataFrame({"row": np.arange(n), "id": rng.permutation(n)})
right = pl.DataFrame({"id": rng.permutation(n)[: n // 2]}).with_columns(value=pl.col("id") * 2)

for lazy in (True, False):
    a, b = (left.lazy(), right.lazy()) if lazy else (left, right)
    for how in ("left", "inner", "full", "semi", "anti"):
        for nulls_equal in (False, True):
            what = (lazy, how, nulls_equal)
            joined = join_wrapper(a, b, on=["id"], how=how, nulls_equal=nulls_equal)
            joined = pl.DataFrame(joined.lazy().collect())
            assert joined.height == (n // 2 if how in ("inner", "semi", "anti") else n), what
            assert joined["row"].is_sorted(), what
            if "value" in joined.columns:
                assert joined.drop_nulls("value").select((pl.col("value") == pl.col("id") * 2).all()).item(), what
        print("ok -", "lazy" if lazy else "eager", how)
    joined = join_list([a, b, b.rename({"value": "again"})], on=["id"], how="left")
    assert pl.DataFrame(joined.lazy().collect())["row"].is_sorted()
print("Joins keep the order of the rows.")
