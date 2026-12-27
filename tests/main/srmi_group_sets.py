"""
group_levels= with separate sets of groups, as a list of lists: occupation
within major occupation, and industry within major industry.

    - a list of names is one set of nested groups, and mistakes are errors
    - the effects are the exact ones for a model with both, whatever the order
      of the sets, the codes, or the rows
    - with every kind of model, the variable is related to both kinds of groups
    - only the set with a group that isn't imputed yet waits for it
"""

import logging

import numpy as np
import polars as pl

from survey_kit import logger
from survey_kit.imputation.parameters import Parameters
from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.utilities.crossed_intercepts import draw_intercepts, encode_groups, fit_intercepts, fit_linear
from survey_kit.imputation.utilities.group_sets import describe, group_columns, group_sets
from survey_kit.imputation.variable import Variable
from survey_kit.utilities.random import RandomData, RandomNumberGenerator, set_seed

logger.setLevel(logging.ERROR)
c = pl.col
MT = Variable.ModelType
SETS = [["major_occ", "occ"], ["major_ind", "ind"]]
set_seed(12)


def fails(function, *words) -> None:
    logger.setLevel(logging.CRITICAL)
    try:
        function()
    except Exception as e:
        assert all(word in str(e) for word in words), str(e)
    else:
        raise AssertionError(f"No error: {words}")
    finally:
        logger.setLevel(logging.ERROR)


# %%
#   How group_levels= is read
assert group_sets(None) == [] and group_sets("state") == [["state"]]
assert group_sets(["major_occ", "occ"]) == [["major_occ", "occ"]] == group_sets([["major_occ", "occ"]])
assert group_sets(SETS) == SETS and group_columns([["state", "occ"], ["state", "ind"]]) == ["state", "occ", "ind"]
assert describe(SETS) == "occ within major_occ + ind within major_ind"
assert Parameters.Regression(group_levels=[["major_occ", "occ"]])["group_levels"] == ["major_occ", "occ"]
assert Parameters.LightGBM(group_levels=SETS)["group_levels"] == SETS
fails(lambda: group_sets(["state", ["major_occ", "occ"]]), "both names and lists")
fails(lambda: group_sets([["state"], []]), "names of columns")
fails(lambda: group_sets([["state"], ["state"]]), "twice")
fails(lambda: group_sets([1, 2]), "names of columns")

# %%
#   Occupations and industries overlap: 60% of an occupation is in one industry
rd = RandomData(4_000, seed=8).index("id").integer("occ", 0, 99).integer("other_ind", 0, 59).float("u", 0, 1).normal("x")
rd.with_columns(ind=pl.when(c("u") < 0.6).then((c("occ") * 7) % 60).otherwise(c("other_ind")))
rd.with_columns(major_occ=c("occ") // 10, major_ind=c("ind") // 10)
for group, sd in {"major_occ": 0.6, "occ": 0.5, "major_ind": 0.6, "ind": 0.5}.items():
    rd.normal(f"e_{group}", sd=sd, by=group)
rd.with_columns(effect=pl.sum_horizontal("^e_.*$"))
rd.normal("y", mean=2 + 0.5 * c("x") + c("effect"), sd=0.8)
rd.with_columns(yn=c("y") > 2, level=c("y").cut([1, 2, 3], labels=["1", "2", "3", "4"]).cast(pl.String).cast(pl.Int64))
rd.drop("other_ind", "u", *(f"e_{group}" for group in ["major_occ", "occ", "major_ind", "ind"]))
truth = rd.to_df(compress=False)

# %%
#   The estimates
donors, recipients = truth[:3_000], truth[3_000:]
X = np.column_stack([np.ones(3_000), donors["x"]])


def linear(sets, donors=donors, recipients=recipients):
    groups = encode_groups(donors, recipients, sets)
    beta, fit, _ = fit_linear(
        groups, np.column_stack([np.ones(donors.height), donors["x"]]), donors["y"].to_numpy(), np.ones(donors.height),
        RandomNumberGenerator(),
    )  # fmt: skip
    return groups, beta, fit


groups, beta, fit = linear(SETS)
assert fit.converged and abs(beta[1] - 0.5) < 0.05, beta
assert abs(np.sqrt(fit.sigma2_e) - 0.8) < 0.05
effect = groups.total_impute([p.mean_v for p in fit.parts])
assert np.corrcoef(effect, recipients["effect"])[0, 1] > 0.95

#   The same as solving for all of the effects at once, given the variances
resid = donors["y"].to_numpy() - X @ beta
Z = np.column_stack([np.eye(n)[codes] for g in groups.sets for n, codes in zip(g.n_nodes, g.codes_model)])
variances = np.repeat(fit.sigma2, [n for g in groups.sets for n in g.n_nodes])
precision = Z.T @ Z / fit.sigma2_e + np.diag(1 / variances)
exact = Z @ np.linalg.solve(precision, Z.T @ resid / fit.sigma2_e)
assert np.abs(exact - fit.total_model(groups)).max() < 1e-4

#   The recipients' draws vary as much as their posterior does
rng = RandomNumberGenerator()
Z_impute = np.column_stack([np.eye(n)[codes] for g in groups.sets for n, codes in zip(g.n_nodes, g.codes_impute)])
sd = np.sqrt(np.einsum("ij,ji->i", Z_impute, np.linalg.solve(precision, Z_impute.T)))
draws = [groups.total_impute(draw_intercepts(groups, resid, np.ones(3_000), fit, rng)[0]) for _ in range(60)]
assert abs(np.std(draws, axis=0, ddof=1).mean() / sd.mean() - 1) < 0.1

#   The order of the sets, the codes and the rows doesn't matter
recode = {name: (c(name) * 37) % 101 for name in group_columns(SETS)}
shuffled = donors.with_columns(**recode).sample(fraction=1, shuffle=True, seed=1)
other, beta_other, fit_other = linear(SETS[::-1], shuffled, recipients.with_columns(**recode))
effect_other = other.total_impute([p.mean_v for p in fit_other.parts])
assert np.abs(beta - beta_other).max() < 0.05
assert np.abs((effect - effect.mean()) - (effect_other - effect_other.mean())).max() < 0.1

#   A fixed amount of shrinkage: every variance is the residual's / k
fit_k = fit_intercepts(groups, resid, np.ones(3_000), rng, variance_ratio_k=5)
assert np.allclose(fit_k.sigma2, fit_k.sigma2_e / 5, rtol=0.02)

# %%
#   Every kind of model
missing = pl.Series(RandomNumberGenerator().random(truth.height) < 0.4)


def between(data: pl.DataFrame, name: str, group: str) -> float:
    """The variance of the groups' averages, among the people who were imputed."""
    return data.filter(missing).select(c(name).cast(pl.Float64).mean().over(group).var()).item()


def impute(name: str, modeltype, parameters: dict, group_levels, **settings) -> pl.DataFrame:
    data = truth.drop("effect").with_columns(pl.when(missing).then(None).otherwise(c(name)).alias(name))
    srmi = SRMI(data, index=["id"], predictors=["x"], n_implicates=1, n_iterations=3, seed=6, bootstrap=SRMI.Bootstrap(enabled=False))
    srmi.add(name, modeltype=modeltype, parameters=parameters, group_levels=group_levels, **settings)
    srmi.run()
    return srmi.df_implicates[0].lazy().collect().sort("id")


Error = Parameters.ErrorDraw
small = {"num_leaves": 8, "min_data_in_leaf": 50, "verbose": -1}
models = {
    "Regression": ("y", MT.Regression, Parameters.Regression()),
    "Regression, random error": ("y", MT.Regression, Parameters.Regression(error=Error.Random)),
    "LightGBM": ("y", MT.LightGBM, Parameters.LightGBM(parameters={**small, "objective": "regression"})),
    "RandomForest": ("y", MT.RandomForest, Parameters.RandomForest(parameters={"n_estimators": 100})),
    "RandomForest, leaf": ("y", MT.RandomForest, Parameters.RandomForest(error=Error.leaf, parameters={"n_estimators": 100})),
    "OrderedCategorical": ("level", MT.OrderedCategorical, Parameters.OrderedCategorical(categories=[1, 2, 3, 4])),
    "Multinomial": ("level", MT.Multinomial, Parameters.Multinomial()),
}  # fmt: skip
try:
    import polyagamma  # noqa: F401
except ImportError:
    pass
else:
    models["Logit"] = ("yn", MT.Regression, Parameters.Regression(model=Parameters.RegressionModel.Logit))
    models["LightGBM, y/n"] = ("yn", MT.LightGBM, Parameters.LightGBM(parameters={**small, "objective": "binary"}))
for label, (name, modeltype, parameters) in models.items():
    both = impute(name, modeltype, parameters, SETS)
    assert both[name].null_count() == 0 and both.height == truth.height, label
    ratios = [between(both, name, group) / between(truth, name, group) for group in ("occ", "ind")]
    print(f"{label:26s} occ {ratios[0]:.2f}, ind {ratios[1]:.2f}")
    assert min(ratios) > 0.75 and max(ratios) < 1.3, (label, ratios)
    if label in ("Regression", "Multinomial"):
        #   (occupation alone loses most of industry's)
        one = impute(name, modeltype, parameters, SETS[0])
        assert between(one, name, "ind") / between(truth, name, "ind") < 0.6, label

#   A list with one list is the same as that list
flat, nested = (impute("y", MT.Regression, Parameters.Regression(), g) for g in (SETS[0], [SETS[0]]))
assert flat.equals(nested)

# %%
#   Occupation is imputed too: its set waits for it, the other one doesn't, and its major group follows it
rng = RandomNumberGenerator()
no_occ = pl.Series(rng.random(truth.height) < 0.2)
data = truth.drop("effect", "yn", "level").with_columns(
    pl.when(missing).then(None).otherwise(c("y")).alias("y"),
    *(pl.when(no_occ).then(None).otherwise(c(name)).alias(name) for name in ("occ", "major_occ")),
)
srmi = SRMI(data, index=["id"], predictors=["x"], categorical=["occ", "ind"], n_implicates=1, n_iterations=2, seed=9)
srmi.add("y", modeltype=MT.Regression, parameters=Parameters.Regression(), group_levels=SETS)
srmi.add("occ", group_levels=["major_ind", "ind"])
srmi.run()
out = srmi.df_implicates[0].lazy().collect()
assert out.select("y", "occ", "major_occ").null_count().sum_horizontal().item() == 0
assert out.filter(c("major_occ") != c("occ") // 10).height == 0

variable = Variable("y", model=["x"], modeltype=MT.Regression, parameters=Parameters.Regression(group_levels=SETS))
variable.exclude_variables_from_models(df=data, additional_exclude=["occ", "major_occ"])
assert variable.parameters["group_levels"] == SETS[1]

#   same_as=, with both answers missing: the model without the other answer still uses industry
srmi = SRMI(data.with_columns(y_before=c("y") + 0), index=["id"], predictors=["x"], n_implicates=1, n_iterations=1)
srmi.add("y", modeltype=MT.Regression, parameters=Parameters.Regression(), same_as="occ", group_levels=SETS)
alone, _, full = srmi.variables
assert alone.parameters["group_levels"] == SETS[1] and full.parameters["group_levels"] == SETS

# %%
#   A missing group is a group: its effect is kept for the next iteration too
no_ind = c("ind") >= 50
data = truth.select(
    "id", "x", *(pl.when(~no_ind).then(name).alias(name) for name in ("major_ind", "ind")), "major_occ", "occ",
    y=pl.when(~missing).then(c("y") + 3 * no_ind),
)  # fmt: skip
srmi = SRMI(data, index=["id"], predictors=["x"], n_implicates=1, n_iterations=3, seed=3)
srmi.add("y", modeltype=MT.LightGBM, parameters=Parameters.LightGBM(parameters={**small, "objective": "regression"}), group_levels=SETS)
srmi.run()
out = srmi.df_implicates[0].lazy().collect().sort("id").filter(missing)
none = out["ind"].is_null()
gap = out.filter(none)["y"].mean() - out.filter(~none)["y"].mean()
expected = truth.filter(missing).select((c("y") + 3 * no_ind).filter(no_ind).mean() - c("y").filter(~no_ind).mean()).item()
assert abs(gap - expected) < 0.3, (gap, expected)

# %%
#   Mistakes, in add()
new = SRMI(data, index=["id"], predictors=["x"], n_implicates=1, n_iterations=1)
fails(lambda: new.add("y", group_levels=[["major_occ", "occ"], ["industry"]]), "industry", "isn't in the data")
fails(lambda: new.add("y", group_levels=["major_occ", ["ind"]]), "both names and lists")
fails(lambda: new.add("y", group_levels=[["occ"], ["y"]]), "can't include it")
assert not new.variables
print("OK")
