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

`model=` can also be an R-style formula, such as `"~age + sex + C(region)"`.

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
| `Multinomial`, `OrderedCategorical` | `Multinomial()`, `OrderedCategorical(categories=[...])` | Unordered and ordered categories |
| `TwoSampleRegression` | `TwoSampleRegression(path_save=...)` | Estimate a regression in one place and draw in another, such as with secure data. See [Choosing Models](choosing-models.md#issue-5-the-model-and-the-missing-values-are-in-different-places) |

For most of them, `error=` sets how the imputed value is chosen:

- `Parameters.ErrorDraw.pmm`, the default, uses the answer of someone with a similar prediction.
- `Parameters.ErrorDraw.Random` uses the prediction plus a random error.
- `Parameters.ErrorDraw.leaf` uses the answer of someone in the same leaves of the trees.

The first two work differently with LightGBM's `quantiles=`. See
[LightGBM Settings](lightgbm.md#issue-1-the-same-average-but-a-different-range).

To estimate separate models for each state, use `By=["state"]`.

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
