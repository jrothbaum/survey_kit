# 6. A Whole Survey

This page puts everything together: it imputes the whole survey, and then estimates averages with standard
errors. The data are made up, so we know the true answers and can compare the estimates to them.

## Impute it

Each line is one of the issues from the earlier pages:

```python
srmi.add_two_part("earnings", yn_var="worked")              # any? how much?
srmi.add("self_employed", universe="worked")                # only asked of workers
srmi.add("hours", universe="worked")
srmi.add_two_part("interest", yn_var="has_interest")        # couples may have joint accounts
srmi.add_two_part(
    "retirement", yn_var="has_retirement", universe=c("age") >= 62  # only asked at 62 and over
)
srmi.add("insured")                                         # everyone was asked
srmi.add("snap", unit="hh")                                 # one answer per household
```

## Estimate from all of the completed files

It's tempting to pick one completed file and use it like any other data. But then your standard errors would
treat imputed values as if people had reported them.

Two things make an estimate uncertain:

1. **The survey is a sample.** A different sample would give a different answer. The replicate weights
   measure this.
2. **Some answers were imputed.** Other plausible values would give a different answer. The differences between
   the completed files measure this.

`mi_ses_from_function()` calculates the estimate in every completed file and combines the two:

```python
from survey_kit.statistics.calculator import StatCalculator
from survey_kit.statistics.multiple_imputation import mi_ses_from_function
from survey_kit.statistics.replicates import Replicates
from survey_kit.statistics.statistics import Statistics

estimates = mi_ses_from_function(
    delegate=StatCalculator,
    df_implicates=srmi.df_implicates,
    arguments=dict(
        statistics=Statistics(stats=["mean"], columns=["earnings", "hours", "snap"]),
        replicates=Replicates(weight_stub="repwt_", n_replicates=40, bootstrap=True),
    ),
    join_on=["Variable"],
)
estimates.print()
```

The [Statistics guide](../statistics.md) covers other statistics and regressions.

## One more setting: `bootstrap=`

The models are estimated from a sample too, so they should also differ between completed files. SRMI does this
by giving people different random weights in each one. People in the same household are related, so give the
whole household the same random weight:

```python
srmi = SRMI(..., bootstrap=SRMI.Bootstrap(index=["household_id"]))
```

## The full example

The example has 3 completed files and 3 iterations, to keep it quick. Use at least 5 and 10.

=== "Code"
    ```python
    --8<-- "tutorials/srmi/impute_a_survey.py"
    ```

=== "Log"
    [View in separate window](../../tutorials/srmi/impute_a_survey.html){:target="_blank"}
    <iframe src="../../../tutorials/srmi/impute_a_survey.html"
        style="width: 100%; height: 800px; border: none;">
    </iframe>

## What next?

- [Multiple imputation standard errors](../statistics.md#exampletutorial): in the "MI SEs" tab, more on calculating
  estimates from the completed files, including your own statistics
- [Regression Adapters](../adapters.md): regressions on the completed files, with Python, R or Stata
- [Your Own Steps](transforms.md): edit rules, and predictors calculated from imputed values
- [LightGBM Settings](lightgbm.md): tuning and matching
- [Building Variables by Hand](variables-and-models.md): full control over each model
