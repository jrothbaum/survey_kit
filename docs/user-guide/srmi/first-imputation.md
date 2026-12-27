# 1. Setting Up an Imputation Model

This page shows how to set up an imputation for a survey. It starts with one variable, and then adds the issues
you run into with survey data one at a time, with the code that handles each. For what SRMI is and how it works,
see the [overview](index.md).

The example is an income survey like the CPS ASEC, with one row for each adult:

| Question | Who is asked | Variables |
|---|---|---|
| Do you have health insurance? | Everyone | `insured` |
| Did you work last year? How much did you earn? | Everyone | `worked`, `earnings` |
| How many hours a week did you work? | People who worked | `hours` |
| Do you have retirement income? How much? | People 62 and over | `has_retirement`, `retirement` |
| Do you have interest income? How much? | Everyone | `has_interest`, `interest` |
| Does your household get SNAP? | One answer per household | `snap` |

The data are made up and come with the package, so you can run the full example below as it is. In the file,
an answer is null if the person skipped the question, and yes/no answers are True or False.

## Start simple

Create the survey, keeping the columns this page uses and giving them simpler names:

```python
from survey_kit.tutorials.data import synthetic_survey

df = synthetic_survey(n_households=2_000).to_df(compress=False)
df = df.select(
    household_id="h_seq",
    person_number="a_lineno",
    spouse_number="a_spouse",
    weight="repwt_0",
    age="a_age",
    sex="a_sex",
    education="a_hga",
    region="gereg",
    insured="hi_yn",
    worked="ern_yn",
    earnings="ern_val",
    hours="hrswk",
    has_retirement="ret_yn",
    retirement="ret_val",
    has_interest="int_yn",
    interest="int_val",
    snap="hfoodsp",
)
```

To use your own data, make `df` your data frame, with one row per person and nulls where an answer is missing.

This imputes health insurance:

```python
from survey_kit.imputation.srmi import SRMI

srmi = SRMI(
    df,
    index=["household_id", "person_number"],
    weight="weight",
    predictors=["age", "sex", "education", "region"],
    n_implicates=5,
    n_iterations=10,
)

srmi.add("insured")

srmi.run()
```

`SRMI()` describes the file: which columns identify a person, the survey weight, and what information you want to use to model the missing variables (`predictors=`). `add()` names a variable to impute, and `run()` imputes it.

`n_implicates=` is the number of completed files to make, and `n_iterations=` is the number of iterations for each.

Every variable you add is also used to predict the others, so you don't need to list them in `predictors=`.

Everything below is added between `SRMI()` and `run()`.

## Issue 1: "Did you have any? How much?"

Most income questions come in two parts. If you impute the parts separately, they can disagree: someone
didn't work, but earned $40,000. And if you only impute the amount, the many people with 0 distort the
predictions for everyone else.

`add_two_part()` keeps the two together. Give it the amount, and then the yes/no variable:

```python
srmi.add_two_part("earnings", yn_var="worked")
```

SRMI first imputes whether the person worked. It then imputes earnings for people who did, using only
other workers, and sets earnings to 0 for people who didn't. Someone who said they worked, but not how
much they earned, only has their earnings imputed.

## Issue 2: Questions only some people were asked

A worker with no answer for hours skipped the question. A retiree with no answer was never asked it, and
shouldn't be given any hours.

`universe=` says who was asked. It can be a yes/no variable, or a condition:

```python
import polars as pl

c = pl.col

srmi.add("hours", universe="worked")
srmi.add_two_part("retirement", yn_var="has_retirement", universe=c("age") >= 62)
```

Everyone else gets 0, or False for a yes/no variable. This works even when `worked` is itself imputed:
people imputed as working get hours, and people imputed as not working get 0. Just add `worked` first,
as `add_two_part("earnings", yn_var="worked")` did above.

[Who Was Asked](who-was-asked.md) has more, including what to do if your file has
already been imputed.

## Issue 3: People live together

Someone's earnings say something about their spouse's earnings, and about whether the household gets
SNAP. If you impute each person as if they lived alone, you'll get couples and households that don't look
like real ones.

`groups=` in `SRMI()` says who lives together, and which of their answers are useful to know:

```python
import narwhals as nw

groups = {
    "hh": SRMI.Group(
        index="household_id",
        sources=["earnings"],
        representative=nw.col("person_number") == 1,
    ),
    "couple": SRMI.Group.pairs(
        unit="household_id",
        line="person_number",
        pointer="spouse_number",
        sources=["earnings", "interest"],
    ),
}

srmi = SRMI(..., groups=groups)
```

The spouse's earnings and interest, and the earnings of the rest of the household, now help to predict
every variable. `spouse_number` is the person number of someone's spouse, or 0 if they don't have one.

### One answer for the whole household

A household either gets SNAP or it doesn't, so everyone in it needs the same answer. `unit=` imputes it
once for the household:

```python
srmi.add("snap", unit="hh")
```

### Joint accounts

Couples with a joint account often report exactly the same interest. Two separate imputations would
almost never match. With `shared="couple"`, SRMI checks which amounts couples tend to report identically.
For those, it imputes whether the second spouse has the same amount as the first, and only imputes a
different amount if not:

```python
srmi = SRMI(..., groups=groups, shared="couple")

srmi.add_two_part("interest", yn_var="has_interest")
```

[Households and Couples](households-and-couples.md) explains each of these settings.

## Issue 4: Some amounts are hard to predict

A salaried worker and a self-employed person can have the same average earnings, but the self-employed
person's could be far higher or lower. A model of the average alone would treat them as the same.

With `quantiles=`, SRMI models the range of likely earnings, and draws values that reflect it. Use it in place
of the line for earnings above:

```python
from survey_kit.imputation.parameters import Parameters

srmi.add_two_part(
    "earnings",
    yn_var="worked",
    parameters=Parameters.LightGBM(quantiles=[0.1, 0.25, 0.5, 0.75, 0.9]),
)
```

It's slower, so save it for the amounts that matter most. [Choosing Models](choosing-models.md) covers
this and other methods.

## Get the results

After `srmi.run()`, `srmi.df_implicates` has the completed files, one for each implicate:

```python
first = srmi.df_implicates[0].lazy().collect()
```

Use all of them for your estimates, not only the first. [A Whole Survey](impute-a-survey.md) shows how.

## All together

Add each variable the way its question was asked:

| The question | Code |
|---|---|
| Everyone was asked | `srmi.add("insured")` |
| The answer is a category | `srmi.add_category("marital")`, see [Choosing Models](choosing-models.md#issue-1-the-answer-is-a-category) |
| Any? How much? | `srmi.add_two_part("earnings", yn_var="worked")` |
| Only asked after a yes to another question | `srmi.add("hours", universe="worked")` |
| Only asked at some ages | `srmi.add_two_part("retirement", yn_var="has_retirement", universe=c("age") >= 62)` |
| One answer per household | `srmi.add("snap", unit="hh")` |

This is the full example. It uses 2 implicates and 3 iterations so that it runs quickly. Start with 5 and
10 for real results.

=== "Code"
    ```python
    --8<-- "tutorials/srmi/add_1_first_imputation.py"
    ```

=== "Log"
    [View in separate window](../../tutorials/srmi/add_1_first_imputation.html){:target="_blank"}
    <iframe src="../../../tutorials/srmi/add_1_first_imputation.html"
        style="width: 100%; height: 800px; border: none;">
    </iframe>

Before you use the results, see [Running and Checking](running-and-reviewing.md) for how to save a long run and
what to check.

**Next:** [Who Was Asked](who-was-asked.md)
