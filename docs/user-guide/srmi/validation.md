# 8. Validation

Is the model any good? You can't compare the imputed values to the true ones, because nobody reported those. But you can
hide answers that people *did* give, impute them the same way, and see how close you get. `validate()` does it in one
call.

## Hide some answers and compare

Set up the imputation as usual, as in [A Whole Survey](impute-a-survey.md), and call `validate()` before `run()`:

```python
check = srmi.validate(hide_share=0.2)
print(check)
```

This hides every answer from 20% of the households, so nobody's own answers help to impute them. Then it runs your
models, and compares many estimates from the imputed answers to the same ones from the reported answers: averages,
percentiles, and how each variable goes with the others.

## Start with the potential issues

What's clearly off is printed first, with the worst at the top:

```
POTENTIAL ISSUES: 9 of the 133 estimates are clearly off, where up to about 7 would be by chance
┌──────────┬─────────────────────────────┬─────┬──────────┬─────────┬────────┬───────────┬────────┬────────┐
│ variable ┆ statistic                   ┆   n ┆ reported ┆ imputed ┆   bias ┆ bias / se ┆    low ┆   high │
╞══════════╪═════════════════════════════╪═════╪══════════╪═════════╪════════╪═══════════╪════════╪════════╡
│ earnings ┆ correlation with insured    ┆ 120 ┆    0.377 ┆   0.230 ┆ -0.146 ┆    -3.936 ┆  0.152 ┆  0.309 │
│ interest ┆ correlation with insured    ┆ 127 ┆    0.263 ┆   0.119 ┆ -0.144 ┆    -3.740 ┆  0.023 ┆  0.216 │
│ worked   ┆ correlation with interest   ┆ 160 ┆    0.291 ┆   0.148 ┆ -0.143 ┆    -3.439 ┆ -0.053 ┆  0.349 │
│ hours    ┆ p50                         ┆ 701 ┆   43.000 ┆  42.200 ┆ -0.800 ┆    -3.136 ┆ 40.840 ┆ 43.560 │
│ hours    ┆ correlation with age        ┆ 701 ┆    0.084 ┆  -0.037 ┆ -0.121 ┆    -3.044 ┆ -0.157 ┆  0.083 │
│ snap     ┆ correlation with unit_n_oth ┆  63 ┆    0.019 ┆  -0.112 ┆ -0.131 ┆    -2.961 ┆ -0.230 ┆  0.007 │
│ hours    ┆ correlation with insured    ┆ 121 ┆    0.177 ┆   0.046 ┆ -0.130 ┆    -2.939 ┆ -0.048 ┆  0.141 │
│ earnings ┆ correlation with hours      ┆ 627 ┆    0.415 ┆   0.315 ┆ -0.099 ┆    -2.691 ┆  0.262 ┆  0.369 │
│ snap     ┆ share                       ┆ 630 ┆    0.106 ┆   0.134 ┆  0.028 ┆     2.110 ┆  0.108 ┆  0.160 │
└──────────┴─────────────────────────────┴─────┴──────────┴─────────┴────────┴───────────┴────────┴────────┘
```

Each row is an estimate that's more than 3 standard errors from the reported one (a large bias), or more than 2 and
outside of its 95% interval, `low` to `high` (a coverage miss). `check.issues` has them all.

Here, most of them are correlations that are too close to 0. People with high earnings are more likely to be insured, and
the imputed answers show only part of that. You'd want to know this before you study who's insured. The share of
households with SNAP is also too high: 13%, and 11% reported it.

## Then each variable

| Column | What it is | What you want |
|---|---|---|
| `reported`, `imputed`, `bias` | The share of "yes" or the average, both ways, and the difference | `bias` that's small next to `se` |
| `mean_error` | How far off the variable's estimates are, on average, in standard errors | About 1 |
| `coverage` | How many of those estimates are in the 95% interval from the completed files | About 0.95 |
| `same`, `by_chance` | How often a person's own answer was imputed, and how often it would be by luck | `same` above `by_chance` |
| `rank_correlation` | For numbers: whether people with high values got high ones | Above 0 |

`check.summary` is this table, and `check.estimates` has every estimate behind it.

## Check the estimates you care about

Pass a function that makes your own statistics:

```python
def by_region(df):
    statistics = Statistics(stats=["mean|not0"], columns="earnings")
    return StatCalculator(df, statistics=statistics, weight="weight", by={"region": ["region"]}, display=False)


check.compare(by_region)
```

It has the same columns: the reported and imputed estimates, the interval, and whether it's covered.

## Look for what the models are missing

`differences()` lists where the imputed answers go with another column differently than the reported ones do. Start with
the variables in the imputation, and then try all of the columns in your original data, including those that aren't in
any model:

```python
check.differences()
check.differences(original)
```

It also compares each person to the others in the groups you set up with `Household`, such as their spouse. Each row is
one variable and one column, with the largest differences first:

| Column | What it is |
|---|---|
| `variable`, `by` | The imputed variable, and the column it goes with |
| `whose` | Whose column it is: empty for the person's own, or the group's name, such as `couple` |
| `group` | The people for whom it's furthest off: a value of the column, or a range of it |
| `reported`, `imputed` | Their average: the share of "yes", or for a number, the average percentile |
| `error` | The difference, in standard errors, compared to everyone's |
| `explains` | How much of the reported answers the column explains, from 0 to 1 |
| `in_model` | Whether the variable's model has that column |

A survey's original file often has the same answer under another name, or its follow-up questions. They come first, with
`explains` near 1. To see the others:

```python
check.differences(original).filter(pl.col("explains") < 0.5)
```

It's a list of places to look, such as a predictor to add, a spouse's answer to include, or a total to recalculate. Which
ones matter is up to you.

With many columns it can take a while. To do less, choose the columns, the imputed variables, or whose columns:

```python
check.differences(original, columns=["occupation", "tenure"], variables=["insured"], whose=["couple"])
```

## What if a whole group hadn't answered?

Choose who to hide, instead of a random share:

```python
srmi.validate(hide_where=c("region") == 4)
```

## Compare models

Make each change to the setup, validate again, and see if the issues go away. A few things to try: a predictor that's
missing, [another model](choosing-models.md), or more iterations.

For a faster check, use part of the data and fewer iterations:

```python
srmi.validate(sample_share=0.25, n_implicates=2, n_iterations=5)
```

`validate()` works on a copy, so when you're happy with the results, call `srmi.run()`.

## The full example

=== "Code"
    ```python
    --8<-- "tutorials/srmi/add_8_validation.py"
    ```

=== "Log"
    [View in separate window](../../tutorials/srmi/add_8_validation.html){:target="_blank"}
    <iframe src="../../../tutorials/srmi/add_8_validation.html"
        style="width: 100%; height: 800px; border: none;">
    </iframe>

## What next?

- [A Real Survey: the CPS](cps-asec.md): the same steps on the CPS ASEC
- [Multiple imputation standard errors](../statistics.md#exampletutorial): in the "MI SEs" tab, more on calculating
  estimates from the completed files, including your own statistics
- [Regression Adapters](../adapters.md): regressions on the completed files, with Python, R or Stata
- [Your Own Steps](transforms.md): edit rules, and predictors calculated from imputed values
- [LightGBM Settings](lightgbm.md): tuning and matching
- [Building Variables by Hand](variables-and-models.md): full control over each model
