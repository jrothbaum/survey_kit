# LightGBM Settings

SRMI imputes with LightGBM unless you choose [another method](choosing-models.md). The defaults are a good
place to start, and you may never need this page. It explains what they do and how to change them.

## How a value is chosen

In each iteration, SRMI draws a new value for everyone who skipped the question, conditional on their predictors
and the latest values of the other variables. There are several ways to make that draw. This is the default,
called predictive mean matching.

LightGBM predicts a value for everyone. Each person who skipped the question is then matched to the 10 people
with the closest predictions who answered it, and gets the answer of one of them, picked at random. With
this method, imputed values are always ones that someone reported, so you won't get negative hours. Other methods,
such as a prediction plus a random error, don't have that property. See `error=` in
[Building Variables by Hand](variables-and-models.md#model-types).

## Issue 1: The same average, but a different range

The expected value isn't always enough to describe what someone might earn. With `quantiles=`, SRMI estimates a
distribution of values for each person and draws from it. See
[Choosing Models](choosing-models.md#issue-2-people-with-the-same-average-can-be-very-different).

```python
Parameters.LightGBM(quantiles=[0.1, 0.25, 0.5, 0.75, 0.9])
```

How the imputed value is drawn depends on `error=`:

- **`Parameters.ErrorDraw.pmm`** (the default) takes several steps:
    1. Draw from each person's estimated distribution. This is only used for their rank: where they fall
       compared to the other people being imputed.
    2. Estimate the marginal distribution of the imputed values, using reported values from predictive mean
       matching.
    3. Give each person the value at the rank they drew.
- **`Parameters.ErrorDraw.Random`** uses the draw itself as the imputed value, interpolating between the
  quantiles and extrapolating beyond the lowest and highest.

With `pmm`, the imputed values are always ones that people reported. With `Random`, they don't have to be.

With `group_levels=`, a group can have a different effect on each quantile. For example, an occupation could raise high
earnings more than low ones.

## Issue 2: One prediction isn't enough to find a similar person

People are matched on their predicted average. For earnings, a few very high values can dominate that prediction, so it
does less well at telling low earners from middle earners. For self-employment income, the same average could be
a steady small profit, or a mix of large profits and losses.

`match_on=` predicts several versions of the variable, and matches people who are close on all of them:

```python
Parameters.LightGBM(
    parameters_pmm=Parameters.pmm(match_on=[None, "log1p(y)"])
)
```

`y` is the variable being imputed, and `None` is the variable as it is. This one matches on predicted earnings
and predicted log earnings. The imputed value is still the donor's actual answer, so nothing has to be converted back.

For self-employment income, you could match on expected income, the chance of a loss, and log income if it's positive:

```python
y = pl.col("y")

srmi.add_two_part(
    "se_income",
    yn_var="has_se_income",
    parameters=Parameters.LightGBM(
        parameters_pmm=Parameters.pmm(
            match_on=[None, "I(y < 0)", pl.when(y > 0).then(y.log1p()).otherwise(0)]
        )
    ),
)
```

For a noisy variable with some wild values, you could match on the chance of being in each range instead. A wild
value then counts the same as any other value in its range:

```python
match_on=["I(y < 1)", "I(y < 1.03)", "I(y < 1.05)", "I(y < 3)"]
```

- Each entry is a formula, or a polars or narwhals expression, that only uses `y`. It needs a value for everyone who
  answered, so the log of a loss is an error. That's checked when you add the variable.
- Each entry is another model to estimate, so it takes longer.
- All of the entries count equally, so two similar ones count twice.
- It works for every model that matches on predictions, such as `Parameters.Regression()` and
  `Parameters.RandomForest()`, but not with `quantiles=`. Yes/no variables ignore it.

## Issue 3: The model fits people it has already seen too well

A flexible model can nearly memorize the people it was estimated from. Its predictions for them would be too
close to their real answers, and they'd be matched to the wrong people.

SRMI handles this by splitting the people who answered into groups, and predicting each group with a model
estimated from the others. This is called cross-fitting. By default there are 5 groups, or 3 if at least 5,000
people answered. To change it, use `cv_folds=`, with 0 to turn it off.

For amounts, only people with an amount other than 0 count toward the 5,000. For yes/no variables, it's the
less common answer that counts.

## Issue 4: Small samples

LightGBM's own settings are meant for large files. With 1,000 people, they'd find patterns that are only noise.
SRMI uses simpler models when fewer people answered:

| People who answered | Leaves | Rounds |
|---|---|---|
| 1,000 | 12 | 33 |
| 5,000 | 23 | 59 |
| 20,000 or more | 31 | About 100 |

Your own values take priority over these. Set them with
`Parameters.LightGBM(parameters={"num_leaves": 20})`.

## Issue 5: Many small groups

With `group_levels=`, or a category with [many small groups](categories.md#issue-4-a-predictor-has-hundreds-of-categories),
each group gets its own effect. For earnings and occupation, each iteration has these steps:

1. **LightGBM predicts earnings** without occupation as a predictor. It starts from the average plus each occupation's
   effect from the last iteration, so it only has to explain the rest.
2. **Each occupation's effect is estimated again**, from what LightGBM didn't explain. An occupation with many people keeps
   most of its difference. One with a few is pulled toward the average, or toward its major occupation if you list both.
3. **People are matched on the two together.** Those who skipped the question get a random draw of their occupation's
   effect, so the completed files differ by how uncertain it is.

For amounts, the effects are from a linear mixed model. For yes/no variables, they're from a logit, which needs
`survey-kit[polyagamma]`. With `quantiles=`, the effect is a predictor in the model for each quantile. With `match_on=`, each
version of the variable has its own.

## Issue 6: Finding better settings

`tune=True` tries 20 combinations of settings and keeps the one that predicts best for people it hasn't seen:

```python
srmi.add("hours", universe="worked", parameters=Parameters.LightGBM(tune=True))
```

It does this once for each variable, before the first iteration, with several variables at a time if there are enough
CPUs and memory. Settings are compared on what the model is trying to
predict: the chance of a yes, an average, or each quantile. With `match_on=`, they're chosen for all of its versions
of the variable together. Groups' effects are included, too. To control the search, or to save the results
and use them again in later runs, make your own `Tuner`:

```python
from survey_kit.imputation.utilities.tuning import FloatRange, HyperparameterSpace, IntRange, Tuner

tuner = Tuner(
    space=HyperparameterSpace(
        num_leaves=IntRange(4, 64, log=True),
        min_data_in_leaf=IntRange(10, 200, log=True),
        learning_rate=FloatRange(0.02, 0.2, log=True),
        num_iterations=IntRange(50, 400, log=True),
    ),
    n_trials=50,
    path_save_dir="output/tuning",
)
srmi.add("hours", universe="worked", parameters=Parameters.LightGBM(tune=True, tuner=tuner))
```

You can use the same tuner for many variables. Each one gets a folder with a file for each model that's tuned, such as
`output/tuning/hours/model.json`. It has the settings, and what they were chosen for. A category that's imputed in steps
has a file for each step. To ignore the saved results and search again, add
`overwrite=True`.

Tuning doesn't always help. It looks for the best predictions, which isn't quite the same as the best imputed
values.

## The full example

This removes some earnings that we know, imputes them three ways, and compares the results to the truth.

=== "Code"
    ```python
    --8<-- "tutorials/srmi/lightgbm_models.py"
    ```

=== "Log"
    [View in separate window](../../tutorials/srmi/lightgbm_models.html){:target="_blank"}
    <iframe src="../../../tutorials/srmi/lightgbm_models.html"
        style="width: 100%; height: 800px; border: none;">
    </iframe>
