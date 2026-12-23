# 4. Choosing Models

Variables use LightGBM with predictive mean matching unless you say otherwise. Its size scales
with the number of donors, so it doesn't need tuning to be reasonable. To change one variable,
add the settings to its `add()`:

| To | Add |
|---|---|
| match donors on the whole predicted distribution, for skewed amounts | `parameters=Parameters.LightGBM(quantiles=[0.1, 0.25, 0.5, 0.75, 0.9])` |
| tune the model | `parameters=Parameters.LightGBM(tune=True)` |
| choose its predictors | `model=["age", "sex"]` |
| use OLS with predictive mean matching | `modeltype=Variable.ModelType.Regression, parameters=Parameters.Regression()` |
| use a logit | the same, with `Parameters.Regression(model=Parameters.RegressionModel.Logit)` |
| use a hot deck | `modeltype=Variable.ModelType.HotDeck, parameters=Parameters.HotDeck(model_list=["age_group", "sex"])` |

Methods can differ by variable within one run. To change the default for all of them, give
`modeltype=` and `parameters=` to `SRMI(...)`.

`srmi.df` is the data and `srmi.variables` is the list of models. You can inspect or change
either before `srmi.run()`. See [Variables and Models](variables-and-models.md) for every model
type.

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
