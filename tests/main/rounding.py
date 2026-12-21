import narwhals as nw

from survey_kit.utilities.random import RandomData
from survey_kit.utilities.rounding import drb_round_table


n_rows = 100
df = (
    RandomData(n_rows=n_rows, seed=12332151)
    .index("index")
    .integer("v_int8", 0, 100000)
    .boolean("v_bool")
    .float("v_float", -1, 1)
    .integer("n", 0, 1_000_000)
    .integer("n_small", 0, 100)
    .to_df()
)

df_rounded = drb_round_table(df)
print(df_rounded.lazy().collect())


df_rounded = drb_round_table(df, columns_n=["n", "n_small"])
print(df_rounded.lazy().collect())


df_rounded = drb_round_table(df.lazy(), columns_n=["n", "n_small"])
print(df_rounded.lazy().collect())


df_rounded = drb_round_table(df.to_pandas())
print(df_rounded)


df_rounded = drb_round_table(df.to_pandas(), columns_n=["n", "n_small"])
print(df_rounded)
print(type(df_rounded))


df_rounded = drb_round_table(df.to_arrow(), columns_n=["n", "n_small"])
print(df_rounded)
print(type(df_rounded))


df_rounded = drb_round_table(
    nw.from_native(df.to_arrow()).lazy(backend="duckdb").to_native(),
    columns_n=["n", "n_small"],
)
print(df_rounded)
print(type(df_rounded))


#   Rounding can raise a value past a small integer type's limit: a count of
#       125 in an Int8 column rounds to 150, and 32,767 in an Int16 column
#       to 32,770 (4 significant digits) - integer columns widen to Int64
import polars as pl

df_small = pl.DataFrame(
    {"n": pl.Series([125, 40], dtype=pl.Int8), "x": pl.Series([32767, 5], dtype=pl.Int16)}
)
df_rounded = drb_round_table(df_small, columns_n=["n"]).lazy().collect()
print(df_rounded)
assert df_rounded["n"].to_list() == [150, 40], df_rounded
assert df_rounded["x"].to_list() == [32770, 5], df_rounded
