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

## Issue 2: The model fits people it has already seen too well

A flexible model can nearly memorize the people it was estimated from. Its predictions for them would be too
close to their real answers, and they'd be matched to the wrong people.

SRMI handles this by splitting the people who answered into groups, and predicting each group with a model
estimated from the others. This is called cross-fitting. By default there are 5 groups, or 3 if at least 5,000
people answered. To change it, use `cv_folds=`, with 0 to turn it off.

For amounts, only people with an amount other than 0 count toward the 5,000. For yes/no variables, it's the
less common answer that counts.

## Issue 3: Small samples

LightGBM's own settings are meant for large files. With 1,000 people, they'd find patterns that are only noise.
SRMI uses simpler models when fewer people answered:

| People who answered | Leaves | Rounds |
|---|---|---|
| 1,000 | 12 | 33 |
| 5,000 | 23 | 59 |
| 20,000 or more | 31 | About 100 |

Your own values take priority over these. Set them with
`Parameters.LightGBM(parameters={"num_leaves": 20})`.

## Issue 4: Finding better settings

`tune=True` tries 20 combinations of settings and keeps the one that predicts best for people it hasn't seen:

```python
srmi.add("hours", universe="worked", parameters=Parameters.LightGBM(tune=True))
```

It does this once for each variable, before the first iteration. To control the search, or to save the results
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

You can use the same tuner for many variables. To ignore the saved results and search again, add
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
