# 4. Choosing Models

Every question uses LightGBM by default, with settings that suit the size of the data. To
change one question, add the settings to its line:

| I want to... | Add |
|---|---|
| model a skewed amount better | `parameters=Parameters.LightGBM(quantiles=[0.1, 0.25, 0.5, 0.75, 0.9])` |
| choose what predicts it | `model=["age", "sex"]` |
| use a regression | `modeltype=Variable.ModelType.Regression, parameters=Parameters.Regression()` |
| use a logit, for a yes/no | the same, with `Parameters.Regression(model=Parameters.RegressionModel.Logit)` |

To change it for every question, give the same `modeltype=` and `parameters=` to `SRMI(...)`
instead.

`srmi` is an ordinary [SRMI](../../api/srmi.md) object at every step. `srmi.df` is the data and
`srmi.variables` is the list of models, and you can look at or change either before
`srmi.run()`.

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
