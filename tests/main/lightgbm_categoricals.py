"""
Survey_kit_Lightgbm: categorical features reach lightgbm as categoricals,
and the weight is a feature exactly when the model names it.

Checked against what lightgbm actually got (the Dataset's columns and the
features its trees split on with "=="), not just what the wrapper logs:
  1. List model, declared string and numeric categoricals
  2. Formula string with a string column (crashed before: only the list
     path recoded strings to integer codes)
  3. C() factors also declared in categorical_feature: listed once
  4. Weight named in the model, ahead of the categoricals in the data: a
     feature, and the categorical indices still point at the right columns
  5. Weight not in the model: a row weight only, not a feature
  6. predict() on new data, with the categories in a different order of
     first appearance, matches predicting the same rows from the training
     frame
"""

import numpy as np
import polars as pl

from survey_kit import logger
from survey_kit.imputation.utilities.lightgbm_wrapper import (
    Survey_kit_Lightgbm as lightgbm_kit,
)

rng = np.random.default_rng(1)
n = 4000
cat_s = rng.choice(["a", "b", "c", "d"], n)
cat_n = rng.integers(0, 6, n)
x1 = rng.normal(size=n)
w = rng.uniform(0.5, 2, n)
effect_s = {"a": 0, "b": 3, "c": -2, "d": 1}
effect_n = np.array([0, 2, -2, 2, -2, 0])
y = (
    np.array([effect_s[c] for c in cat_s])
    + effect_n[cat_n]
    + x1
    + 0.5 * w
    + rng.normal(size=n)
)
#   Weight first, so a weight dropped from the features would shift every
#       categorical index after it
df = pl.DataFrame({"w": w, "y": y, "cat_s": cat_s, "cat_n": cat_n, "x1": x1})


def fit(model, categorical_feature=None, weight="w", data=df):
    parameters = {"num_iterations": 30, "verbose": -1}
    if categorical_feature is not None:
        parameters["categorical_feature"] = categorical_feature
    m = lightgbm_kit(df=data, y="y", formula=model, weight=weight, parameters=parameters)
    m.train(show_eval=False)
    return m


def categorical_splits(m) -> set:
    dump = m.model.dump_model()
    names = dump["feature_names"]
    found = set()

    def walk(node):
        if "split_feature" in node:
            if node["decision_type"] == "==":
                found.add(names[node["split_feature"]])
            walk(node["left_child"])
            walk(node["right_child"])

    for tree in dump["tree_info"]:
        walk(tree["tree_structure"])
    return found


def dataset_categoricals(m) -> list:
    names = m.train_data.get_data().schema.names
    return [names[i] for i in m.categorical_feature]


def predictions(df_prediction) -> np.ndarray:
    if isinstance(df_prediction, pl.LazyFrame):
        df_prediction = df_prediction.collect()
    return df_prediction["___prediction"].to_numpy()


#   1) List model, declared string and numeric categoricals
logger.info("=== 1) list model ===")
m = fit(["cat_s", "cat_n", "x1"], ["cat_s", "cat_n"])
assert m.model.feature_name() == ["cat_s", "cat_n", "x1"], m.model.feature_name()
assert dataset_categoricals(m) == ["cat_s", "cat_n"], dataset_categoricals(m)
assert m.categoricals_by_name == ["cat_s", "cat_n"], m.categoricals_by_name
assert categorical_splits(m) == {"cat_s", "cat_n"}, categorical_splits(m)

#   2) Formula string with a string column (declared or not)
logger.info("=== 2) formula string with a string column ===")
for declared in (["cat_n"], ["cat_s", "cat_n"]):
    m = fit("~cat_s + cat_n + x1", declared)
    assert sorted(m.categoricals_by_name) == ["cat_n", "cat_s"], m.categoricals_by_name
    assert sorted(dataset_categoricals(m)) == ["cat_n", "cat_s"]
    assert categorical_splits(m) == {"cat_s", "cat_n"}, categorical_splits(m)

#   3) C() factors also declared: no duplicates
logger.info("=== 3) C() factors, also declared ===")
m = fit("~C(cat_s) + C(cat_n) + x1", ["cat_n"])
assert sorted(m.categoricals_by_name) == ["cat_n", "cat_s"], m.categoricals_by_name
assert len(m.categorical_feature) == 2, m.categorical_feature
assert categorical_splits(m) == {"cat_s", "cat_n"}, categorical_splits(m)

#   4) Weight named in the model: a feature, indices still right
logger.info("=== 4) weight in the model ===")
for model in (["w", "cat_s", "cat_n", "x1"], "~w + cat_s + cat_n + x1"):
    m = fit(model, ["cat_s", "cat_n"])
    assert m.weight_is_predictor
    assert "w" in m.model.feature_name(), m.model.feature_name()
    assert sorted(dataset_categoricals(m)) == ["cat_n", "cat_s"], dataset_categoricals(m)
    assert categorical_splits(m) == {"cat_s", "cat_n"}, categorical_splits(m)
    assert np.allclose(m.train_data.get_weight(), w)
    importance = m.importance()
    importance = importance.collect() if hasattr(importance, "collect") else importance
    assert set(importance["Feature"]) <= set(m.model.feature_name())

#   5) Weight not in the model: a row weight only
logger.info("=== 5) weight not in the model ===")
m = fit(["cat_s", "cat_n", "x1"], ["cat_s", "cat_n"])
assert not m.weight_is_predictor
assert "w" not in m.model.feature_name()
assert np.allclose(m.train_data.get_weight(), w)

#   6) predict() on new data recodes the categories as training did
logger.info("=== 6) predict on new data ===")
for model in (["cat_s", "cat_n", "x1"], "~cat_s + cat_n + x1"):
    m = fit(model, ["cat_n"])
    #   Reversed and without the first category's rows: a fresh coding of
    #       this frame would give different codes
    df_new = df.reverse().filter(pl.col("cat_s") != "a")
    p_new = predictions(m.predict(df_predict=df_new))
    keep = (df.reverse()["cat_s"] != "a").to_numpy()
    p_train = predictions(m.predict())[::-1][keep]
    assert np.allclose(p_new, p_train), np.abs(p_new - p_train).max()

logger.info("lightgbm_categoricals: all checks passed")
