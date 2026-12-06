# Categorical Predictors & Group Effects

The [Variable Types & Models](variable-types-and-models.md) page covers variables *being
imputed* that are categorical. This page covers two different, related situations: a
categorical column being used as a *predictor* for something else, and a grouping variable
(like state or household) whose effect you want captured without treating it as an ordinary
predictor.

## Categorical predictors

If a text/category column (like an industry code) is used as a predictor and you don't tell
`simple_model()` about it, the model behind the scenes would either mis-handle it as a plain
number or crash outright. Declare it with `categorical_predictors=[...]` and it's handled
correctly wherever it shows up as a predictor:

- For models with native categorical support (LightGBM, XGBoost, CatBoost), it's passed
  through directly.
- For models without native support (RandomForest, and the categorical-variable default
  models), it's automatically one-hot encoded instead.

You don't need to separately list a variable that's already declared `ordered_categorical` or
`unordered_categorical` in `classes` - that's picked up automatically wherever it's used as a
predictor for something else.

## Group effects

People in the same state, county, or household tend to be more alike than the population as
a whole. `group_levels` captures that with a random intercept for each group, instead of
adding the group as an ordinary dummy-coded predictor.

- **Small groups borrow strength.** A large group's effect is estimated mostly from its own
  data. A small group's is pulled toward the overall average, so a group with only a few
  observations doesn't get an extreme effect from noise.
- **Nested groups.** Give a list from coarsest to finest, like
  `["state", "county", "hhid"]`. Each level gets its own effect, and the model estimates how
  much each level matters.
- **Uncertainty carries through.** Each implicate draws the group effects rather than using
  one fixed estimate, so your standard errors reflect what's uncertain about them. A
  recipient in a group with no observed values gets a draw for a typical group.

The grouping columns are automatically left out of the ordinary predictors, and can't have
missing values.

If you use a survey weight, it's automatically added as a predictor for variables with group
effects.

Group effects work with LightGBM (the default), Regression (OLS and Logit), RandomForest,
XGBoost, CatBoost, and SklearnModel. They aren't available for LightGBM quantile models.

Group effects with a Logit model, or a LightGBM model with a binary objective, need an
optional extra package:

```bash
pip install "survey-kit[polyagamma]"
```

If there are too few groups to estimate how much a level matters, you can fix it instead with
`group_shrinkage_k` in the model's parameters: a group of n observations is then pulled
toward the average by a factor of n / (n + k).

## Walkthrough

=== "Code"
    ```python
    --8<-- "tutorials/srmi/simple_model_categorical_and_group.py"
    ```

=== "Log"
    [View in separate window](../../tutorials/srmi/simple_model_categorical_and_group.html){:target="_blank"}
    <iframe src="../../../tutorials/srmi/simple_model_categorical_and_group.html"
        style="width: 100%; height: 800px; border: none;">
    </iframe>
