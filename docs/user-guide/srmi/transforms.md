# Your Own Steps

Sometimes the imputation needs a step that's particular to your survey: an edit rule, or a predictor you
calculate yourself. If it uses imputed values, it has to be repeated every time those values change.

`transforms=` runs your code just before or after a variable is imputed, in every iteration. It's part of
`srmi.add()` and `srmi.add_two_part()`.

## Issue 1: An edit rule

Suppose everyone 65 and over who skipped the insurance question should be counted as insured, because they
have Medicare. Use `post=`, which runs just after the variable is imputed:

```python
from survey_kit.imputation.variable import Variable

srmi.add(
    "insured",
    transforms=Variable.Transforms(
        post=pl.when(c("insured_missing") & (c("age") >= 65))
        .then(True)
        .otherwise("insured")
        .alias("insured"),
    ),
)
```

`insured_missing` is a column you create before you start, so that the rule doesn't change what people
reported. Applying the rule here, and not after the run, means that the other variables are predicted from the
corrected values.

## Issue 2: A predictor calculated from imputed values

SNAP depends on the household's earnings per adult. That changes each time earnings is imputed. Use `pre=`,
which runs just before the variable is imputed, to recalculate it:

```python
earnings_per_adult = c("earnings").mean().over("household_id").alias("earnings_per_adult")

srmi.add(
    "snap",
    unit="hh",
    model=["earnings_per_adult", "age", "region"],
    transforms=Variable.Transforms(pre=earnings_per_adult),
)
```

The column has to be in your file before you create `SRMI()`. Add earnings before SNAP, so that no one's
earnings are missing when it's calculated.

## Issue 3: A total

If nothing is predicted from it, a total doesn't need to be part of the imputation. Calculate it afterwards, in
every completed file:

```python
completed = [
    d.lazy().collect().with_columns(income=c("earnings") + c("retirement"))
    for d in srmi.df_implicates
]
```

## More options

- **A function.** `Variable.PrePost.Function(my_function, parameters={...})` calls
  `my_function(df=df, ...)` and uses the data it returns. Use it for steps that don't fit in an expression.
- **Once, not every iteration.** `pre_initialize=` runs before the first iteration, and `post_finalize=` after
  the last, for example to drop columns you no longer need.
- **Leaving out a predictor at first.** If a variable is imputed before the values its predictor is calculated
  from, the predictor is still missing in the first iteration. Add
  `predictors=Variable.Predictors(exclude_first_iteration=["earnings_per_adult"])`.
- **Two-part variables.** `add_two_part()` takes `transforms=` too. `pre=` runs before the yes/no is imputed, and
  `post=` after the amount is, so your step sees both. If it changes one, change the other to match.

## The full example

=== "Code"
    ```python
    --8<-- "tutorials/srmi/transforms.py"
    ```

=== "Log"
    [View in separate window](../../tutorials/srmi/transforms.html){:target="_blank"}
    <iframe src="../../../tutorials/srmi/transforms.html"
        style="width: 100%; height: 800px; border: none;">
    </iframe>
