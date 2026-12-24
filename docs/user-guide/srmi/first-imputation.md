# 1. Setting Up an Imputation Model

An imputation has four steps:

```python
from survey_kit.imputation.srmi import SRMI

srmi = SRMI(
    df,
    index="person_id",
    weight="weight",
    predictors=["age", "sex", "education"],
    n_implicates=5,
    n_iterations=10,
)
srmi.add("insured")
srmi.add_two_part("earnings", yn_var="worked")
srmi.add("hours", universe="worked")
srmi.run()

implicates = srmi.df_implicates
```

1. `SRMI()` has the data and the settings for the whole imputation.
2. `srmi.add()` adds a variable to impute.
3. `srmi.add_two_part()` adds an amount that some people don't have.
4. `srmi.run()` imputes them.

## `SRMI()`

- `index=` is the column, or columns, that identify a record.
- `weight=` is the survey weight.
- `predictors=` is the list of columns that predict every variable.
- `n_implicates=` is how many completed files to make. The differences between them measure the
  uncertainty from imputing.
- `n_iterations=` is how many times to go through all of the variables. Each time, the variables
  are imputed again using the latest values of the others.

## `srmi.add()`

`srmi.add()` adds one variable, such as insurance coverage or hours worked:

```python
srmi.add("insured")
```

**Model.** Each variable is predicted from `predictors`. Each model also includes the other
variables you impute (unless you add them to the list to be excluded). The default model is
[LightGBM](lightgbm.md), which finds interactions and nonlinearities itself.

To exclude a variable from a model, use `Variable.Predictors(exclude=[...])`:

```python
from survey_kit.imputation.variable import Variable

srmi.add("insured", predictors=Variable.Predictors(exclude=["hours"]))
```

To define a different prediction model for a specific variable, use `model=`:

```python
srmi.add("insured", model=["age", "earnings"])
```

**Universe.** `universe=` says who is in the variable's universe. Hours is only asked of workers:

```python
srmi.add("hours", universe="worked")
```

Hours is imputed for workers and set to 0 for everyone else.

Always set the universe for a variable that has one. SRMI uses it to choose the donors, to decide
which variables to exclude from each model, and to keep hours consistent when `worked` is imputed.
See [Why the universe matters](who-was-asked.md#why-the-universe-matters).

## `srmi.add_two_part()`

`srmi.add_two_part()` adds two variables: whether someone has an amount, and the amount.

```python
srmi.add_two_part("earnings", yn_var="worked")
```

`worked` is imputed first. `earnings` is then imputed for people who worked, and set to 0 for
everyone else.

It takes `model=` and `universe=` too.

## `srmi.run()`

`srmi.run()` imputes the variables in the order you added them. The completed files are in
`srmi.df_implicates`, one for each implicate.

Missing values are filled by predictive mean matching. For each variable, LightGBM predicts a
value for everyone in the universe. Each person with a missing value is matched to the 10 people
with the closest predictions who reported the variable, and gets the value of one of them, picked
at random. [Choosing Models](choosing-models.md) shows how to use another method.

## Walkthrough

=== "Code"
    ```python
    --8<-- "tutorials/srmi/add_1_first_imputation.py"
    ```

=== "Log"
    [View in separate window](../../tutorials/srmi/add_1_first_imputation.html){:target="_blank"}
    <iframe src="../../../tutorials/srmi/add_1_first_imputation.html"
        style="width: 100%; height: 800px; border: none;">
    </iframe>

**Next:** [Universes and Allocation Flags](who-was-asked.md)
