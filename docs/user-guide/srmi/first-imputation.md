# 1. Your First Imputation

`srmi.add()` sets up a chained (SRMI) imputation one variable at a time. You give the skip
pattern, and SRMI builds the models:

```python
srmi = SRMI(
    df,
    index="person_id",
    weight="weight",
    predictors=["age", "sex", "education"],
    n_implicates=5,
    n_iterations=10,
)
srmi.add_two_part("earnings", yn_var="worked")   # receipt, then amount
srmi.add("hours", parent="worked")               # in universe if worked
srmi.add("insured")                              # everyone in universe
srmi.run()

implicates = srmi.df_implicates                  # a list of completed files
```

## What it does

- **Model.** Each variable is predicted from `predictors`, every other variable you add, and
  other household members' values if you [set up groups](households-and-couples.md). The
  default is [LightGBM](lightgbm.md), which finds interactions and nonlinearities itself.
- **Draw.** Predictive mean matching: each recipient gets the reported value of one of the 10
  donors with the closest predictions. Models are fit to, and donors come from, reported
  values only.
- **Amounts.** `add_two_part` imputes receipt, then the amount among recipients.
- **Skip patterns.** With `parent="worked"`, hours is modeled and imputed only for workers, and
  is 0 for everyone else, including people imputed as not working.
- **Uncertainty.** Each implicate has its own Bayesian bootstrap of the sample, so the
  implicates vary with the models' uncertainty as well as the draws.

**Order.** Variables are imputed in the order you add them, and a parent has to come before
its children. In the first iteration, each model leaves out the variables that haven't been
imputed yet. After that, it uses all of them except its own parent and children, which are left
out throughout.

**Predictors.** LightGBM, the other tree models and the hot deck accept missing values in
`predictors`. `Regression` models don't. To have a predictor's own missing values imputed, add
it as a variable instead.

## Add a variable

It takes one line before `srmi.run()`. The new variable goes into every other model, and
they go into its model:

```python
srmi.add_two_part("child_support", yn_var="has_child_support")
```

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
