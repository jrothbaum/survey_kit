"""
Plots from results computed on each backend in SURVEY_KIT_TEST_BACKEND (see
_backends.py; all four by default) draw the same figure as from polars:
plot.quantiles (with and without CI areas), plot.line, plot.coefplot (from a
StatCalculator and from multiple-imputation results), plot.stacked_bar, and that plot.combine writes their page.
"""

import tempfile
from pathlib import Path

import narwhals as nw
import numpy as np
import polars as pl

from survey_kit import plot
from survey_kit.statistics.calculator import StatCalculator
from survey_kit.statistics.multiple_imputation import mi_ses_from_function
from survey_kit.statistics.replicates import Replicates
from survey_kit.statistics.statistics import Statistics
from survey_kit.utilities.random import RandomData

from _backends import backends, to_backend

groups = ["a", "b", "c", "d"]
data = RandomData(n_rows=1_200, seed=1).index("index")
data = data.integer("year", 2016, 2018).integer("group_id", 0, 3)
data = data.float("income", 1_000, 90_000).float("impact", 1, 5)
for i in range(5):
    data = data.float(f"weight_{i}", 0.5, 1.5)
df = data.to_df(compress=False).with_columns(
    pl.col("group_id").replace_strict(dict(enumerate(groups)), return_dtype=pl.String).alias("group")
)
replicates = Replicates(weight_stub="weight_", n_replicates=4, bootstrap=True)


def calculate(d, stats: list[str], column: str, by: list[str]) -> StatCalculator:
    return StatCalculator(
        d,
        statistics=Statistics(stats=stats, columns=[column]),
        weight="weight_0",
        replicates=replicates,
        by={"by": by},
        display=False,
    )


def figure_data(fig) -> list:
    """What a figure draws: each trace's name, x and y, and the annotations."""
    def values(v):
        if v is None:
            return None
        out = []
        for x in v:
            if isinstance(x, (float, np.floating)):
                out.append(None if np.isnan(x) else round(float(x), 6))
            elif isinstance(x, (int, np.integer)):
                out.append(int(x))
            else:
                #   (labels that are numbers, also to 6 digits)
                try:
                    out.append(round(float(x), 6))
                except (TypeError, ValueError):
                    out.append(x)
        return out

    traces = [(t.name, values(t.x), values(t.y)) for t in fig.data]
    annotations = [(values([a.text])[0], values([a.x])[0], a.y) for a in (fig.layout.annotations or [])]
    return [traces, annotations]


def figures(backend: str) -> dict:
    d = to_backend(df, backend)
    out = {}

    sc = calculate(d, ["q10", "q50", "q90"], "income", ["year"])
    out["quantiles"] = plot.quantiles(sc, round_output=False)
    out["quantiles, CI areas"] = plot.quantiles(sc, ci_level=0.95, ci_area=True, round_output=False)
    out["quantiles, rounded"] = plot.quantiles(sc)
    out["line"] = plot.line(sc, x_columns=["q10", "q90"], order=["income / 2018", "income / 2016"])

    sc = calculate(d, ["mean"], "income", ["group", "year"])
    out["coefplot"] = plot.coefplot(
        sc, column="mean", category="group", series="year", ci_level=0.95,
        order=["c", "a", "d", "b"], headers={"c": "First", "d": "Second"}, round_output=False,
    )

    #   From multiple-imputation results
    implicates = [
        to_backend(df.with_columns(pl.col("income") * (1 + 0.01 * i)), backend) for i in range(3)
    ]
    mi = mi_ses_from_function(
        delegate=StatCalculator,
        df_implicates=implicates,
        arguments=dict(
            statistics=Statistics(stats=["mean"], columns=["income"]),
            weight="weight_0",
            replicates=replicates,
            by=dict(by=["group", "year"]),
            display=False,
        ),
        join_on=["Variable", "group", "year"],
        parallel=False,
    )
    out["coefplot, MI"] = plot.coefplot(
        mi, column="mean", category="group", series="year", ci_level=0.95, round_output=False
    )

    year = nw.col("year")
    items = {
        str(y): calculate(nw.from_native(d).filter(year == y).to_native(), ["sum"], "impact", ["group"])
        for y in [2016, 2017, 2018]
    }
    items["All"] = calculate(d, ["sum"], "impact", ["group"])
    out["stacked_bar"] = plot.stacked_bar(
        items, column="sum", category="group", total_key="All", round_output=False
    )
    #   combine builds a page rather than one figure: it has to write
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "combined.html"
        plot.combine({"One": out["quantiles"], "Two": out["coefplot"]}, label="Which:").write_html(
            str(path), include_plotlyjs="cdn"
        )
        assert path.stat().st_size > 0
    return out


baseline = None
for backend in backends(default="all"):
    print(backend)
    found = {name: figure_data(fig) for name, fig in figures(backend).items()}
    for name, (traces, _) in found.items():
        assert traces and all(t[1] for t in traces), f"{backend} {name}: empty figure"
    if baseline is None:
        baseline = (backend, found)
    else:
        first, expected = baseline
        for name in expected:
            assert found[name] == expected[name], f"{backend} vs {first}: {name} draws differently"
    print(f"  {len(found)} figures" + ("" if baseline[0] == backend else f", all match {baseline[0]}"))

print("Plots draw the same figures on every backend run.")
