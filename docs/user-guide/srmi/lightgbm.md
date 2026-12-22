# LightGBM: Quantiles, Cross-Fitting and Tuning

LightGBM is the default model for binary and continuous variables. It finds interactions and
nonlinearities without you specifying them.

## Predicted mean matching

By default (`error=Parameters.ErrorDraw.pmm`) each recipient gets the observed value of one of
the donors with the closest predictions, so imputed values are always real values from the
data.

## Quantile models

```python
Parameters.LightGBM(quantiles=[0.1, 0.25, 0.5, 0.75, 0.9])
```

Instead of one prediction of the mean, fit a model for each quantile and match donors on all
of them. Donors are then similar in where they would fall in the distribution, not just in
their expected value. This helps most for skewed amounts whose spread varies, like earnings.

## Cross-fitting

Donors are matched on out-of-fold predictions: the donors are split into folds, and each
donor's prediction comes from a model that didn't see it. Otherwise a flexible model's
in-sample predictions for donors would be overfit and look closer to their own values than a
recipient's ever could. `cv_folds="auto"` (the default) uses 3 folds when there are at least
5,000 informative donors (nonzero amounts, or the rarer class of a y/n) and 5 below that.
`cv_folds=0` turns it off.

## Default settings

Untuned, LightGBM's settings are scaled to the number of informative donors: smaller trees and
fewer rounds for small samples, where LightGBM's own defaults (31 leaves, 100 rounds) fit noise
and blur weak relationships, and those defaults for large ones. Leaves always hold at least 50
donors (fewer for tiny samples). The scaling comes from tuned models of CPS ASEC income items;
it's fast and good enough for most variables. Anything you set in `parameters=` wins.

| Informative donors | Leaves | Rounds |
|---|---|---|
| 1,000 | 12 | 33 |
| 5,000 | 23 | 59 |
| 20,000+ | 31 | ~100 |

## Tuning

```python
Parameters.LightGBM(tune=True)
```

Searches the settings you didn't set (leaves, leaf size, learning rate, rounds) with optuna:
20 trials, scored on held-out error (mse for a yes/no, mae for an amount). Slower, and usually
somewhat better than the defaults. To control the search, pass your own tuner:

```python
from survey_kit.imputation.utilities.tuning import Tuner, HyperparameterSpace, IntRange, FloatRange

tuner = Tuner(
    space=HyperparameterSpace(
        num_leaves=IntRange(4, 64, log=True),
        min_data_in_leaf=IntRange(10, 200, log=True),
        learning_rate=FloatRange(0.02, 0.2, log=True),
        num_iterations=IntRange(50, 400, log=True),
    ),
    n_trials=50,
    path_save_dir="/data/imputation/tuning",
)
Parameters.LightGBM(tune=True, tuner=tuner)
```

Tuning runs once per variable, before the first iteration, on the observed values. Each trial
holds out one fold's share of the donors, so it trains on as many as a cross-fit model will.
Results are saved by variable (in the tuner's `path_save_dir`, or the run's own folder) and
reused by later runs (and by a variable's other passes); `Tuner(overwrite=True)` redoes them.
The same tuner can be shared by many variables.

## Walkthrough

=== "Code"
    ```python
    --8<-- "tutorials/srmi/lightgbm_models.py"
    ```

=== "Log"
    [View in separate window](../../tutorials/srmi/lightgbm_models.html){:target="_blank"}
    <iframe src="../../../tutorials/srmi/lightgbm_models.html"
        style="width: 100%; height: 800px; border: none;">
    </iframe>
