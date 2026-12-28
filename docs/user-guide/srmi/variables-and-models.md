# Building Variables by Hand

`srmi.add()` is a shortcut. Each time you call it, it makes one or more `Variable` objects and puts them in
`srmi.variables`. You can make them yourself when you need something `add()` doesn't do, or when you're
generating a long list of variables with code.

You can mix the two. Use `add()` for most variables, and `AddVariable()` for the exceptions:

```python
from survey_kit.imputation.parameters import Parameters
from survey_kit.imputation.variable import Variable

srmi.add_two_part("earnings", yn_var="worked")

srmi.AddVariable(
    Variable(
        "insured",
        model=["age", "sex", "education", "earnings"],
        modeltype=Variable.ModelType.LightGBM,
        parameters=Parameters.LightGBM(),
    )
)
```

`model=` can also be an R-style formula, such as `"~age + sex + C(region)"`. Text predictors are treated as
categories either way. `C()` is for categories stored as numbers. With a list, you can name those once instead, in
`SRMI(categorical=[...], ordered={...})`, and every model uses them the way it needs to. LightGBM, XGBoost and
CatBoost use categories in a list directly. With a formula, XGBoost and CatBoost get a 0/1 column for each category.

`SklearnModel` gets a 0/1 column for each category. To handle them yourself, make your `factory` a scikit-learn
`Pipeline`, or use `prepare_data=`.

## The same thing, both ways

| | With `add()` | By hand |
|---|---|---|
| Any? How much? | `srmi.add_two_part("earnings", yn_var="worked")` | `df, variables = Variable.two_part(df, "earnings", yn_var="worked", ...)` |
| Only asked after a yes | `universe="worked"` | `parent="worked"` |
| Only asked of a known group | `universe=c("age") >= 62` | `sample=Variable.Sample(Where=nw.col("age") >= 62)` |
| One answer per household | `unit="hh"` | `unit="hh"` |
| Joint accounts | `shared="couple"` | `df, variables = Variable.shared_value(df, amount, groups, "couple")` |
| Predictors | Everything, unless you use `model=` | Only what's in `model=` |

`two_part()` and `shared_value()` add columns to the data, so use the `df` they return when you create
`SRMI()`. `shared_value()` takes the amount variable that `two_part()` made, and its variables replace that
amount in your list.

## What you have to take care of

`add()` does these for you:

1. **Order.** Variables are imputed in the order of the list. Put a parent before the variables that depend on
   it.
2. **Values outside a fixed universe.** `sample=` leaves everyone else alone. They should already have 0, or
   whatever value means "not asked".
3. **Other people's answers.** Creating a group adds columns to the data, but you have to put the ones you want
   in `model=`:

    | Column | What it is |
    |---|---|
    | `couple_oth_earnings` | The spouse's earnings |
    | `hh_oth_earnings` | The total for everyone else in the household |
    | `hh_tot_earnings` | The total for the whole household, if the group has `total=True` |
    | `hh_n_oth` | The number of other people in the household |

4. **Household answers.** A variable with `unit="hh"` is imputed from one person's row, so use predictors that
   describe the household, such as `hh_tot_earnings`.

SRMI still does the rest. It updates the group columns as earnings are imputed. It keeps a variable and the ones
that depend on it out of each other's models. And if `couple_oth_earnings` is in the model for `earnings`, it
imputes one spouse and then uses that value for the other.

## Model types

| `Variable.ModelType` | `Parameters` | What it does |
|---|---|---|
| `Regression` | `Regression(model=OLS or Logit)` | Fit a regression, then draw (by default, by predictive mean matching. `parameters_pmm=Parameters.pmm(knearest=10)` sets how many people to match to) |
| `LightGBM` | `LightGBM()` | Gradient boosting, with quantile models and tuning. See [LightGBM Settings](lightgbm.md) |
| `HotDeck` | `HotDeck(model_list=[...])` | Donors from the same cell, from arrays kept while going through the file |
| `StatMatch` | `StatMatch(model_list=[...])` | Donors from the same cell, by joining recipients to donors |
| `RandomForest`, `XGBoost`, `CatBoost` | `RandomForest()`, ... | Other tree ensembles |
| `SklearnModel` | `SklearnModel(factory=...)` | Any scikit-learn-style estimator (`factory` returns a new one) |
| `SRMI.Imputer`, your own class | `Imputer()` | Anything else. See [Your own model](#your-own-model) |
| `Multinomial`, `OrderedCategorical` | `Multinomial()`, `OrderedCategorical(categories=[...])` | Unordered and ordered categories: the answer of someone in the same leaf of a random tree. `add()` picks these for you. See [Categories](categories.md) |
| `TwoSampleRegression` | `TwoSampleRegression(path_save=...)` | Estimate a regression in one place and draw in another, such as with secure data. See [Choosing Models](choosing-models.md#issue-5-the-model-and-the-missing-values-are-in-different-places) |

For most of them, `error=` sets how the imputed value is chosen:

- `Parameters.ErrorDraw.pmm`, the default, uses the answer of someone with a similar prediction. `match_on=` matches on
  more than one version of the variable, such as earnings and log earnings. See
  [LightGBM Settings](lightgbm.md#issue-2-one-prediction-isnt-enough-to-find-a-similar-person).
- `Parameters.ErrorDraw.Random` uses the prediction plus a random error. For a yes/no variable, it draws a yes with the
  predicted probability.
- `Parameters.ErrorDraw.leaf` uses the answer of someone in the same leaves of the trees. It's for `RandomForest`,
  `XGBoost`, `CatBoost`, `OrderedCategorical`, and a `SklearnModel` with trees.

The first two work differently with LightGBM's `quantiles=`. See
[LightGBM Settings](lightgbm.md#issue-1-the-same-average-but-a-different-range).

To estimate separate models for each state, use `By=["state"]`.

## Your own model

If you have a model that isn't in the list, write a class with two methods, and use it as `modeltype=`. `fit()` gets the
people who answered. `predict()` gets the people to predict for.

`returns` says how far your model goes, and SRMI does the rest from there:

- **`SRMI.Imputer.Predictions`**: the expected value for each person. SRMI matches them to people with similar
  predictions, as it does for its own models.
- **`SRMI.Imputer.Draws`**: the imputed values. SRMI uses them as they are.

This one returns predictions:

```python
from sklearn.ensemble import ExtraTreesRegressor

class Trees(SRMI.Imputer):
    returns = SRMI.Imputer.Predictions

    def __init__(self, trees=200):      # any settings you like
        self.trees = trees

    def fit(self, X, y, weight, seed):
        self.model = ExtraTreesRegressor(self.trees, random_state=seed)
        self.model.fit(X.to_numpy(), y.to_numpy(), sample_weight=weight.to_numpy())

    def predict(self, X, seed):
        return SRMI.Imputer.Predictions(self.model.predict(X.to_numpy()))

srmi.add("hours", universe="worked", modeltype=Trees(trees=500))
```

This one is a Bayesian regression that makes its own draws:

```python
import numpy as np

class BayesRegression(SRMI.Imputer):
    returns = SRMI.Imputer.Draws
    draws_parameters = True             # fit() draws the coefficients

    def fit(self, X, y, weight, seed):
        rng = np.random.default_rng(seed)
        x, y, w = self.matrix(X), y.to_numpy(), (weight / weight.mean()).to_numpy()
        inverse = np.linalg.pinv(x.T @ (x * w[:, None]))
        beta = inverse @ (x.T @ (w * y))
        self.sigma = np.sqrt((w * (y - x @ beta) ** 2).sum() / rng.chisquare(len(y) - x.shape[1]))
        self.beta = rng.multivariate_normal(beta, self.sigma**2 * inverse)

    def predict(self, X, seed):
        x = self.matrix(X)
        errors = np.random.default_rng(seed).normal(0, self.sigma, len(x))
        return SRMI.Imputer.Draws(x @ self.beta + errors)

    def matrix(self, X):
        return X.with_columns(intercept=1.0).to_numpy().astype(float)
```

What the methods get is always the same:

| | |
|---|---|
| `X` | A polars DataFrame of the predictors, with the same columns in both methods. Text columns are Enums. It can have constant or repeated columns, and missing values if your predictors do |
| `y`, `weight` | polars Series |
| `seed` | An integer. Use it for anything random, so that runs can be repeated |

`Predictions()` and `Draws()` take a polars Series or a one-dimensional numpy array, with a value for each row of `X`, in
the same order. SRMI checks them.

Four things to know:

- **Uncertainty.** SRMI reweights people at random before each fit, so that the completed files differ by how uncertain
  the model is. Use `weight`, or that's lost. If your model can't, set `uses_weight = False`, and SRMI repeats rows
  instead. If your model draws its own parameters, as a Bayesian one does, set `draws_parameters = True`, and `weight` is
  the survey weight. If you set that when it isn't true, your confidence intervals will be too narrow.
- **Predictions are for numbers and yes/no variables.** For a yes/no variable, return the probability. For categories,
  return draws. With predictions, `parameters=Parameters.Imputer(...)` has the settings for matching and for `error=`.
- **Draws have no donor.** For a yes/no variable with follow-up questions, SRMI uses the donor's answers to them until
  each one is imputed. Without one, someone who changes to a yes starts with 0 for all of them, which can bias them. SRMI
  warns you, and names the variables.
- **Groups.** With predictions, `group_levels=["state", "county"]` adds each group's effect to them, as for SRMI's own
  models. `y` is then each answer less its group's effect, so it's a number that can be negative, for a yes/no variable
  too. A model that makes draws can use the groups as predictors instead.

## Example: every variable by hand

=== "Code"
    ```python
    --8<-- "tutorials/srmi/variables_and_models.py"
    ```

=== "Log"
    [View in separate window](../../tutorials/srmi/variables_and_models.html){:target="_blank"}
    <iframe src="../../../tutorials/srmi/variables_and_models.html"
        style="width: 100%; height: 800px; border: none;">
    </iframe>

## Example: a whole survey, mixing both

This is the survey from [A Whole Survey](impute-a-survey.md), with a different model for each variable, a
[calculated predictor](transforms.md) and a hand-built hot deck. It has limits on CPUs and memory, and runs
until it settles.

=== "Code"
    ```python
    --8<-- "tutorials/srmi/putting_it_together.py"
    ```

=== "Log"
    [View in separate window](../../tutorials/srmi/putting_it_together.html){:target="_blank"}
    <iframe src="../../../tutorials/srmi/putting_it_together.html"
        style="width: 100%; height: 800px; border: none;">
    </iframe>
