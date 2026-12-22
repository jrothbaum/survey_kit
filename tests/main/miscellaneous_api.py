"""
What docs/api/miscellaneous.md says about the utilities, checked by running it:
FormulaBuilder's examples, get_model_frame, DataFrameList, compress_df,
Serializable, Config and RandomData's seed.

Several didn't work: function() and polynomial() built formulas that
couldn't be parsed, DataFrameList's calculate_stats(), average() and load()
failed, Config.ram came back as text, date() ignored the seed.
"""

import tempfile
from copy import deepcopy
from datetime import date

import narwhals as nw
import polars as pl

from survey_kit import config
from survey_kit.serializable import Serializable
from survey_kit.statistics.statistics import Statistics
from survey_kit.utilities.compress import compress_df
from survey_kit.utilities.dataframe_list import DataFrameList
from survey_kit.utilities.formula_builder import FormulaBuilder, get_model_frame
from survey_kit.utilities.random import RandomData

#   FormulaBuilder: each method's formula, and that it can be evaluated
df = pl.DataFrame(
    {
        "y": [1.0, 2, 3, 4],
        "age": [20, 30, 40, 55],
        "income": [1.0, 2, 3, 5],
        "experience": [1.0, 2, 4, 3],
        "education": ["college", "high_school", "high_school", "none"],
        "region": ["a", "b", "a", "c"],
        "income_wages": [1, 2, 3, 4],
        "income_self_employment": [0, 1, 0, 1],
        "a": [1, 2, 3, 4],
        "b": [1, 2, 1, 2],
        "c": [3, 1, 2, 1],
    }
)
interaction = ["a", "b", "c"]
for method, kwargs, formula, n_columns in [
    ("continuous", dict(columns=["age", "income"]), "y~1+age+income", 3),
    ("function", dict(columns="income", function_item="log"), "y~1+log(income)", 2),
    ("scale", dict(columns=["age", "experience"]), "y~1+scale(age)+scale(experience)", 3),
    ("scale", dict(columns="income", standardize=False), "y~1+center(income)", 2),
    ("polynomial", dict(columns="age", degree=3), "y~1+poly(age,degree=3,raw=True)", 4),
    ("polynomial", dict(columns="age", degree=2, center=True), "y~1+poly(age,degree=2,raw=False)", 3),
    ("polynomial", dict(columns=["age", "income"], degree=2),
     "y~1+poly(age,degree=2,raw=True)+poly(income,degree=2,raw=True)", 5),
    ("simple_interaction", dict(columns=["age", "income"]), "y~1+(age+income)^2", 4),
    ("simple_interaction", dict(columns=interaction, no_base=True), "y~1+(a+b+c)^2-(a+b+c)", 4),
    ("interact_clauses", dict(clause1="age+income", clause2="region"), "y~1+(age+income)*(region)", 9),
    ("factor", dict(columns="region"), "y~1+C(region)", 3),
    ("factor", dict(df=df, columns="education", reference="high_school"),
     "y~1+C(education, contr.treatment, base=2)", 3),
    ("formula_with_varnames_in_brackets", dict(clause="y~1+{income_*}+age"),
     "y~1+income_wages+income_self_employment+age", 4),
]:
    fb = FormulaBuilder(df=df, lhs="y")
    getattr(fb, method)(**kwargs)
    assert fb.formula == formula, (method, fb.formula)
    assert get_model_frame(fb.formula, df).width == n_columns, (method, get_model_frame(fb.formula, df).columns)
powers = get_model_frame("~0+poly(age,degree=3,raw=True)", df).to_numpy()
assert (powers.T == [df["age"].to_numpy() ** k for k in (1, 2, 3)]).all()
fb = FormulaBuilder(df=df, lhs="income")
fb += "age + education"
assert fb.formula == "income~1+age+education"
assert FormulaBuilder.expand(formula="y~a*b") == "y~1+a+b+a:b"
#   On the class, with no dataframe
assert FormulaBuilder.continuous(columns=["a", "b"]) == "+a+b"
frame = get_model_frame("~1+age+C(region)", df.to_pandas())
assert list(frame.columns) == ["(Intercept)", "age", "C(region)b", "C(region)c"]

#   DataFrameList, eager and lazy
one = pl.DataFrame({"g": ["x", "y", "y"], "v": [1.0, 2.0, 3.0], "yes": [True, False, True]})
two = one.with_columns(pl.col("v") * 3)
for lazy in [False, True]:
    items = [one.lazy(), two.lazy()] if lazy else [one, two]
    df_list = DataFrameList(items)
    average = df_list.average()
    assert isinstance(average, pl.LazyFrame if lazy else pl.DataFrame)
    assert average.lazy().collect().to_dict(as_series=False) == {
        "g": ["x", "y", "y"], "v": [2, 4, 6], "yes": [1, 0, 1]
    }
    keyed = [d.lazy().collect().with_row_index("id") for d in items]
    average = DataFrameList([keyed[0], keyed[1].reverse()]).average(order_by="id")
    assert average.to_dict(as_series=False) == {
        "id": [0, 1, 2], "g": ["x", "y", "y"], "v": [2, 4, 6], "yes": [1, 0, 1]
    }

    stats = Statistics(stats=["mean"], columns=["v"])
    estimates = df_list.calculate_stats(stats, by={"g": ["g"]}, display=False)
    means = [e.lazy().collect().sort("g")["mean"].to_list() for e in estimates]
    assert means == [[1, 2.5], [3, 7.5]], means
    sc = df_list.calculate_stats_average(stats, display=False, round_output=False)
    assert sc.df_estimates.lazy().collect()["mean"].to_list() == [4]

    assert [d.lazy().collect().height for d in df_list.filter(nw.col("v") == 3)] == [1, 1]
    longer = df_list + [items[0]]
    assert (len(df_list), len(longer), len(deepcopy(longer))) == (2, 3, 3)

    #   Serializable: found from the class or from the folder's name
    with tempfile.TemporaryDirectory() as path:
        longer.save(f"{path}/saved")
        for loader in [DataFrameList, Serializable]:
            loaded = loader.load(f"{path}/saved")
            assert type(loaded) is DataFrameList
            assert all(a.lazy().collect().equals(b.lazy().collect()) for a, b in zip(loaded, longer))

#   compress_df
df = pl.DataFrame({"age": [34.0, 61.0], "worked": [0, 1], "wage": [20.5, 31.0], "code": ["01", "02"]})
assert list(compress_df(df).schema.values()) == [pl.Int8, pl.Boolean, pl.Float64, pl.String]
df = compress_df(df, no_boolean=True, check_string=True)
assert list(df.schema.values()) == [pl.Int8, pl.Int8, pl.Float64, pl.Int8]

#   Config
ram = config.ram
config.ram = 8 * 1024**3
assert (config.mem_in_gb, config.mem_in_mb) == (8, 8192)
config.ram = ram

#   RandomData: every kind of column repeats with the seed


def random_data() -> pl.DataFrame:
    return (
        RandomData(n_rows=500, seed=7)
        .index("index")
        .boolean("boolean")
        .integer("integer", 1, 3)
        .float("float", 0, 1)
        .date("date", date(2020, 1, 1), date(2020, 1, 10))
        .datetime("datetime", date(2020, 1, 1), date(2020, 1, 2))
        .choice("choice", ["a", "b"])
        .to_df(compress=False)
    )


df = random_data()
assert df.equals(random_data())
assert df["boolean"].dtype == pl.Boolean and 0.4 < df["boolean"].mean() < 0.6
assert (df["date"].min(), df["date"].max()) == (date(2020, 1, 1), date(2020, 1, 10))

print("PASSED")
