# 4. Choosing Models

You don't have to choose a model. By default, SRMI uses LightGBM, which finds nonlinearities and
interactions without being told about them. For example, it can find that earnings rise with age and then
fall, or that education matters more for some ages than others.

This page covers the times you'd want something else. You can use a different model for each variable.

## Issue 1: The answer is a category

The default model treats a variable as a number. Marital status isn't one: if married is 1 and widowed is 4.  The values 1 and 4 have no cardinal meaning (widowed isn't 4 times married) and they aren't 'ordered' in any meaningful sense.

Say which columns are categories when you set up the SRMI, and then add them like anything else:

```python
srmi = SRMI(
    df,
    index=["household_id", "person_number"],
    predictors=["age", "sex", "education", "region"],
    categorical=["marital", "region", "occupation"],
    ordered={"education": ["no diploma", "high school", "some college", "college"], "health": None},
)
srmi.add("marital")
srmi.add("health")
srmi.add("occupation", universe="worked", no_value=-1)
```

- **`categorical=`** is for categories without an order. Text columns already count as categories when they're
  predictors, but you need this to impute them.
- **`ordered=`** is for categories with an order. List them from lowest to highest, or use `None` if they're numbers
  that are already in order.
- **`no_value=`** is what to use for people who weren't asked. It's only needed with `universe=`.

The imputed value is always the answer of someone similar who answered. Both kinds are also treated as categories when
they predict other variables, so an occupation code of 4720 isn't an amount. This doesn't apply if you write `model=`
as a formula. There, use `C(occupation)`.

### One variable at a time

`add_category()` does the same for one variable, without `categorical=` or `ordered=`. If you use both,
`add_category()` wins.

```python
srmi.add_category("marital")
srmi.add_category("health", ordered=True)
```

### In steps

One model for the whole variable is usually enough. If you'd rather decide what's imputed first, list the steps:

```python
c = pl.col
srmi.add_category(
    "education",
    ordered=True,
    steps=[c("education") >= 39, c("education") >= 43],   # finished high school? then: finished college?
)
```

Each step has its own model, and only uses people it still matters for: someone who didn't finish high school isn't
in the model for college. Everyone gets the education of the person they were matched to in their last step. If that
leaves more than one possibility, such as a bachelor's or a doctorate, `split_within=True` fits another model within the group to
choose between them.

A step can also be a category, such as the major group of an occupation. Many small steps can weaken
relationships: with 15 of them, the relationship between education and earnings was 7% too weak in our tests, compared with 3%
for one model.

Yes/no variables don't need this.

## Issue 2: People with the same average can be very different

A salaried worker and a self-employed person may both be expected to earn $60,000, but the self-employed person could be more likely to earn almost nothing or several hundred thousand than a salaried worker. By default, SRMI draws a value from people with a similar expected value, which assumes that the expected value is enough to characterize the distribution. When it isn't, use `quantiles=` to estimate a distribution of values to draw from:

```python
from survey_kit.imputation.parameters import Parameters
from survey_kit.imputation.variable import Variable

srmi.add_two_part(
    "earnings",
    yn_var="worked",
    parameters=Parameters.LightGBM(quantiles=[0.1, 0.25, 0.5, 0.75, 0.9]),
)
```

It fits one model for each quantile, so it's slower. It's most useful for amounts like earnings that vary
much more for some people than others.

## Issue 3: A predictor doesn't belong in a model

By default, each variable is predicted from everything: `predictors=` and all of the other variables you
add. To leave something out of one model:

```python
srmi.add("insured", predictors=Variable.Predictors(exclude=["marital"]))
```

To list exactly what to use:

```python
srmi.add("hours", universe="worked", model=["age", "sex", "earnings"])
```

You don't need to do this for a universe. SRMI already keeps `hours` out of the model for `worked`.

## Issue 4: You may want to use a different method

LightGBM is only the default. You can use any of these for a variable instead:

| Method | `modeltype=` | `parameters=` |
|---|---|---|
| Linear regression | `Variable.ModelType.Regression` | `Parameters.Regression()` |
| Logit | `Variable.ModelType.Regression` | `Parameters.Regression(model=Parameters.RegressionModel.Logit)` |
| Hot deck | `Variable.ModelType.HotDeck` | `Parameters.HotDeck(model_list=["age_group", "sex"])` |
| Statistical match | `Variable.ModelType.StatMatch` | `Parameters.StatMatch(model_list=["age_group", "sex"])` |
| Random forest | `Variable.ModelType.RandomForest` | `Parameters.RandomForest()` |
| XGBoost | `Variable.ModelType.XGBoost` | `Parameters.XGBoost()` |
| CatBoost | `Variable.ModelType.CatBoost` | `Parameters.CatBoost()` |
| Any scikit-learn model | `Variable.ModelType.SklearnModel` | `Parameters.SklearnModel(factory=...)` |

The hot deck and statistical match both take a value from a donor with the same values of the variables in
`model_list=`. The hot deck goes through the file in order, keeping recent donors for each cell, and the
statistical match joins recipients to donors directly. If a cell has no donors, the hot deck drops the last
variable in the list and tries again. For the statistical match, add `sequential_drop=True` to do the same.

To give an example using a different model, to impute insurance with a logit:

```python
srmi.add(
    "insured",
    modeltype=Variable.ModelType.Regression,
    parameters=Parameters.Regression(model=Parameters.RegressionModel.Logit),
)
```

To change the default for every variable, use `modeltype=` and `parameters=` in `SRMI()`.
[Building Variables by Hand](variables-and-models.md#model-types) has more on each method.

## Issue 5: The model and the missing values are in different places

Sometimes the data you'd estimate the model from can't leave a secure environment, but the file you want to
impute is somewhere else. A two-sample regression splits the work: estimate the model in one place, save it, and
draw the values in the other.

Where the secure data are, estimate the model and save it with `path_save=`:

```python
srmi = SRMI(
    df_secure,
    index=["household_id", "person_number"],
    n_implicates=1,
    n_iterations=1,
    bootstrap=SRMI.Bootstrap(enabled=False),
)
srmi.add(
    "earnings",
    universe="worked",
    model=["age", "sex", "education"],
    modeltype=Variable.ModelType.TwoSampleRegression,
    parameters=Parameters.TwoSampleRegression(path_save="/projects/survey/earnings_model"),
)
srmi.run()
```

Then take the `earnings_model` folder to the other file, and use `load_from_save=True`. The secure data aren't
needed:

```python
srmi = SRMI(df, index=["household_id", "person_number"], n_implicates=5, n_iterations=1)
srmi.add(
    "earnings",
    universe="worked",
    model=["age", "sex", "education"],
    modeltype=Variable.ModelType.TwoSampleRegression,
    parameters=Parameters.TwoSampleRegression(path_load="/projects/survey/earnings_model", load_from_save=True),
)
srmi.run()
```

- **What's saved** is a set of small CSV and JSON files that you can open and review before they leave: the
  regression coefficients, and the distribution of reported values for groups of people with similar predictions. They
  are calculated from the secure data, so they may need a disclosure review. `save_disclosure_support=True` also saves
  the number of people in each group, for the reviewer.
- **The predictors** have to be numbers, and be in both files with the same names and meaning. Turn categories into 0/1
  columns first.
- **The secure file needs at least one missing value** for the variable. If there's nothing to impute, the model isn't
  estimated or saved. If there aren't any, set a few to null.
- **Use a full path** for `path_save=` and `path_load=`. A relative one is saved in a temporary folder, not where you
  ran the code.
- **The highest amounts are understated.** By default, the saved distribution stops at the 90th percentile of each group,
  and values above that are extrapolated. For amounts with a long upper tail, such as earnings, add higher ones with
  `continuous_qtiles_y_cuts=[0.1, 0.25, 0.5, 0.75, 0.9, 0.95]`. The more you add, the more people you need in each
  group.
- **For a yes/no variable**, add `is_boolean=True`.
- **The uncertainty in the model itself isn't included**, because every completed file uses the same saved
  coefficients. Standard errors will be somewhat too small.

## Issue 6: You want the most accurate model you can get

LightGBM's settings control how much detail it looks for. SRMI picks them from the number of people who
answered. To search for better ones for a variable:

```python
srmi.add("hours", universe="worked", parameters=Parameters.LightGBM(tune=True))
```

It takes much longer, and the improvement is often small. [LightGBM Settings](lightgbm.md) has the details.

## The full example

=== "Code"
    ```python
    --8<-- "tutorials/srmi/add_4_choosing_models.py"
    ```

=== "Log"
    [View in separate window](../../tutorials/srmi/add_4_choosing_models.html){:target="_blank"}
    <iframe src="../../../tutorials/srmi/add_4_choosing_models.html"
        style="width: 100%; height: 800px; border: none;">
    </iframe>

**Next:** [Running and Checking](running-and-reviewing.md)
