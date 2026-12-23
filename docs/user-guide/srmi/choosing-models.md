# 4. Choosing Models

The default method is LightGBM. To use another one for a variable, add it to that variable's
`add()`:

```python
srmi.add(
    "insured",
    modeltype=Variable.ModelType.Regression,
    parameters=Parameters.Regression(model=Parameters.RegressionModel.Logit),
)
```

| Method | `modeltype=` | `parameters=` |
|---|---|---|
| LightGBM | the default | `Parameters.LightGBM()` |
| OLS | `Variable.ModelType.Regression` | `Parameters.Regression()` |
| Logit | `Variable.ModelType.Regression` | `Parameters.Regression(model=Parameters.RegressionModel.Logit)` |
| Hot deck | `Variable.ModelType.HotDeck` | `Parameters.HotDeck(model_list=["age_group", "sex"])` |

[Variables and Models](variables-and-models.md) has the rest.

To change the method for every variable, give `modeltype=` and `parameters=` to `SRMI()`.

## Skewed amounts

For a skewed amount, such as earnings, use `quantiles=`. LightGBM then predicts each of those
percentiles instead of the mean, and people are matched on all of them:

```python
parameters=Parameters.LightGBM(quantiles=[0.1, 0.25, 0.5, 0.75, 0.9])
```

## Tuning

`Parameters.LightGBM(tune=True)` searches for the best LightGBM settings for the variable.
Without it, the settings depend on how many people reported the variable.

## Walkthrough

=== "Code"
    ```python
    --8<-- "tutorials/srmi/add_4_choosing_models.py"
    ```

=== "Log"
    [View in separate window](../../tutorials/srmi/add_4_choosing_models.html){:target="_blank"}
    <iframe src="../../../tutorials/srmi/add_4_choosing_models.html"
        style="width: 100%; height: 800px; border: none;">
    </iframe>

**Next:** [A Whole Survey](impute-a-survey.md)
