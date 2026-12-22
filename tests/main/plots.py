"""
survey_kit.plot figures hold the estimates they claim to, where they should be.

Checks each function's traces against df_estimates, and:
    - coefplot: order runs top to bottom, each header directly above its row
    - stacked_bar: mixed-sign layers stack on opposite sides of zero
    - order with no matching label is an error, a partly matching one and a
      rename that matches nothing are warnings (they drew empty or
      unrenamed figures without a word)
    - faceted SRMI diagnostics label every panel's own scale
"""

import tempfile
from pathlib import Path

import polars as pl
import plotly.express as px

from survey_kit import plot
from survey_kit.imputation.srmi import _free_panels
from survey_kit.plot import _reshape
from survey_kit.statistics.calculator import StatCalculator
from survey_kit.statistics.replicates import Replicates
from survey_kit.statistics.statistics import Statistics
from survey_kit.utilities.random import RandomData

warnings = []
_reshape.logger.warning = lambda message, *args: warnings.append(message)

years = [2016, 2017, 2018]
groups = ["a", "b", "c", "d"]
data = RandomData(n_rows=1_200, seed=1).index("index")
data = data.integer("year", 2016, 2018).integer("group_id", 0, 3)
data = data.float("income", 1_000, 90_000).float("impact", 1, 5)
for i in range(5):
    data = data.float(f"weight_{i}", 0.5, 1.5)
df = data.to_df().with_columns(
    pl.col("group_id").replace_strict(dict(enumerate(groups)), return_dtype=pl.String).alias("group")
)


def calculate(d: pl.DataFrame, stats: list[str], column: str, by: list[str]) -> StatCalculator:
    return StatCalculator(
        d,
        statistics=Statistics(stats=stats, columns=[column]),
        weight="weight_0",
        replicates=Replicates(weight_stub="weight_", n_replicates=4, bootstrap=True),
        by={"by": by},
    )


def raises(f, text: str):
    try:
        f()
    except ValueError as e:
        assert text in str(e), e
    else:
        raise AssertionError("no error")


#   line / quantiles
sc = calculate(df, ["q10", "q50", "q90"], "income", ["year"])
est = sc.df_estimates.lazy().collect()
fig = plot.quantiles(sc, round_output=False)
assert [t.name for t in fig.data] == [f"income / {y}" for y in years]
for t, y in zip(fig.data, years):
    assert list(t.x) == [10, 50, 90]
    assert list(t.y) == list(est.filter(pl.col("year") == y).select("q10", "q50", "q90").row(0))
fig = plot.quantiles(sc, ci_level=0.95, ci_area=True)
assert len(fig.data) == 6 and all(len(t.x) for t in fig.data)

order = ["income / 2018", "income / 2016"]
fig = plot.line(sc, x_columns=["q10", "q90"], order=order)
assert [t.name for t in fig.data] == order and all(len(t.x) == 2 for t in fig.data)

rename = {f"income / {y}": f"{'New' if y == 2018 else 'Old'}:{y}" for y in years}
fig = plot.quantiles(sc, rename=rename, group_by=":")
assert list(fig._group_map) == ["Old", "New"], fig._group_map
assert warnings == [], warnings

raises(lambda: plot.quantiles(sc, order=["income / 2016.0"]), "matches none of the labels")
fig = plot.quantiles(sc, order=order + ["income / 2030"])
assert [t.name for t in fig.data] == order
assert len(warnings) == 1 and "income / 2030" in warnings.pop()
plot.quantiles(sc, rename={"income / 2016.0": "2016"}, ci_level=0.95)
assert len(warnings) == 1 and "rename" in warnings.pop()

#   coefplot
sc = calculate(df, ["mean"], "income", ["group", "year"])
est = sc.df_estimates.lazy().collect()
order = ["c", "a", "d", "b"]
fig = plot.coefplot(
    sc, column="mean", category="group", series="year", ci_level=0.95,
    order=order, headers={"c": "First", "d": "Second"}, round_output=False,
)
axis = dict(zip(fig.layout.yaxis.ticktext, fig.layout.yaxis.tickvals))
top_down = sorted(axis, key=axis.get, reverse=True)
assert top_down == ["<b>First</b>", "c", "a", "<b>Second</b>", "d", "b"], top_down
assert fig.layout.yaxis.range[0] < min(axis.values()) and fig.layout.yaxis.range[1] > max(axis.values())
for i, (t, y) in enumerate(zip(fig.data, years)):
    assert t.name == str(y) and len(t.x) == 4
    for x_i, y_i in zip(t.x, t.y):
        group = min(groups, key=lambda g: abs(axis[g] - y_i))
        assert abs(axis[group] - 0.1 * i - y_i) < 1e-9
        assert x_i == est.filter(pl.col("group") == group, pl.col("year") == y)["mean"].item()
raises(lambda: plot.coefplot(sc, column="mean", category="group", series="year", order=["z"]), "matches none")

#   stacked_bar: 2016's group a is flipped, so that bar goes both ways
flip = (pl.col("year") == 2016) & (pl.col("group") == "a")
df = df.with_columns(pl.when(flip).then(-pl.col("impact")).otherwise("impact").alias("impact"))
items = {str(y): calculate(df.filter(pl.col("year") == y), ["sum"], "impact", ["group"]) for y in years}
items["All"] = calculate(df, ["sum"], "impact", ["group"])
fig = plot.stacked_bar(items, column="sum", category="group", total_key="All", round_output=False)
assert fig.layout.barmode == "relative"
assert [t.name for t in fig.data] == [str(y) for y in years]
assert [list(t.y) for t in fig.data] == [groups] * 3
totals = [sum(t.x[i] for t in fig.data) for i in range(4)]
labels = {a.y: (float(a.text), a.x) for a in fig.layout.annotations}
for i, (g, total) in enumerate(zip(groups, totals)):
    assert abs(labels[g][0] / total - 1) < 1e-6
    #   At the end of the bar, not at the (smaller) net total
    end = sum(t.x[i] for t in fig.data if t.x[i] > 0)
    assert abs(labels[g][1] / end - 1) < 1e-6
low, high = fig.layout.xaxis.range
assert fig.data[0].x[0] < 0 and low < fig.data[0].x[0]
assert high > max(sum(t.x[i] for t in fig.data if t.x[i] > 0) for i in range(4))

#   A category only a later layer has
items = {
    "2016": calculate(df.filter(pl.col("year") == 2016, pl.col("group") != "d"), ["sum"], "impact", ["group"]),
    "2017": items["2017"],
}
fig = plot.stacked_bar(items, column="sum", category="group")
assert list(fig.data[0].y) == groups and fig.data[0].x[3] is None and fig.data[1].x[3] > 0
raises(lambda: plot.stacked_bar(items, column="sum", category="group", order=["z"]), "matches none")
assert warnings == [], warnings

#   combine
with tempfile.TemporaryDirectory() as path:
    path = Path(path) / "combined.html"
    plot.combine({"One": fig, "Two": fig}, label="Which:").write_html(str(path), include_plotlyjs="cdn")
    html = path.read_text()
    assert "Which:" in html and html.count("Plotly.newPlot") == 2

#   Faceted diagnostics
d = pl.DataFrame({"x": [1, 2] * 2, "y": [1, 2, 100, 200], "v": ["y1", "y1", "y2", "y2"]})
fig = px.line(d.to_dict(as_series=False), x="x", y="y", facet_col="v")
_free_panels(fig, x=True)
assert [a.text for a in fig.layout.annotations] == ["y1", "y2"]
for axis in [fig.layout.yaxis, fig.layout.yaxis2, fig.layout.xaxis2]:
    assert axis.showticklabels and axis.matches is None

print("PASSED")
