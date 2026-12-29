# 4. Households and Couples

People who live together are alike. Someone's earnings are related to their spouse's, couples share bank
accounts, and some answers are about the whole household. If you impute each person as if they lived alone,
the couples and households in your completed file won't look like real ones, and neither will anything you
calculate from them, such as household income or poverty.

## Issue 1: SRMI doesn't know who lives together

Tell it with `household=`:

```python
import polars as pl

c = pl.col

people = SRMI.Household(
    unit="household_id",
    line="person_number",
    partner="spouse_number",
    head=c("person_number") == 1,
)

srmi = SRMI(..., household=people)
```

- `unit=` is the household's id. Everyone with the same one lives together.
- `line=` is each person's number within the household.
- `partner=` is the number of the person's spouse, or 0 if they don't have one. To include unmarried partners, use a column
  with their partner's number instead.
- `head=` picks one person in each household, for [answers about the whole household](#issue-4-one-answer-for-the-whole-household).

| household_id | person_number | spouse_number | |
|---|---|---|---|
| 1 | 1 | 2 | Married to person 2 |
| 1 | 2 | 1 | Married to person 1 |
| 1 | 3 | 0 | No spouse |

## Issue 2: The answers of people who live together are related

Once SRMI knows who lives together, it uses the others' answers to the same question. Your hours are predicted with your
spouse's hours, and with the total for everyone else in the household.

If two of them skipped the question, SRMI imputes one first and uses that value to predict the other. The two are
then related, as they are for people who answered.

### Add something else to one model

Other things about the spouse and the household can help, too. Your spouse's hours say something about your earnings.
Ask for them where you add the variable:

```python
srmi.add_two_part("earnings", yn_var="worked", partner_variables=["hours"])
```

`household_variables=` is the same for everyone else in the household: the total of an amount, or how many said yes.

### ... or to every model

Some things matter for nearly every question. What your spouse and the rest of your household earn says something about
how much you work, and whether you're insured. Say that they're for every model:

```python
people = SRMI.Household(
    ...,
    partner_in_every_model=["age", "education", "earnings"],
    household_in_every_model=["earnings"],
)
```

| | In one model, in `add()` | In every model, in `Household()` |
|---|---|---|
| The spouse's value | `partner_variables=` | `partner_in_every_model=` |
| The total for everyone else in the household | `household_variables=` | `household_in_every_model=` |

The same question's answers are there without asking. To leave them out, use `same_question=False` in either place.

These can be variables you impute, such as earnings, or not, such as age. You don't have to add any of them to
`predictors=`. The imputed ones are updated as they're imputed, and they aren't in your completed files.

### Count children, workers, or anything else

For something other than a total of the others' answers, use a summary. Give a value for each person, and how to
combine them:

```python
Summary = SRMI.Household.Summary

people = SRMI.Household(
    ...,
    summaries={
        "children": Summary(c("age") < 18, "count", uses=["age"], in_every_model=True),
        "full_time": Summary(c("hours") >= 35, "count", uses=["hours"]),
        "longest_hours": Summary(c("hours"), "max", uses=["hours"], include_me=False),
    },
)

srmi.add("snap", unit="hh", household_variables=["full_time"])
```

- The first part is a number or a yes/no for each person, as a polars or narwhals expression.
- The second is `"count"` (how many said yes), `"sum"`, `"mean"`, `"max"` or `"min"`.
- `uses=` lists the variables in the expression. If you impute one of them, the summary is updated each time.
- `include_me=False` leaves the person themselves out. Otherwise it's about the whole household.
- `in_every_model=True` puts it in every model. Without that, it's only in the ones that ask for it by name.

A summary of the whole household never gives away someone's own answer. While SRMI imputes your hours, `full_time` only
counts the others. Once that's done, it counts you again.

??? tip "More choices"
    - **Regressions.** For people without a partner, the `sp_` columns are missing. LightGBM can use them that way.
      Regressions can't, so set `missing_value=0`: people without a partner get 0, and `no_partner` tells them apart from a
      real 0.
    - **Other names.** Set `partner_prefix=` and `unit_prefix=`.
    - **Other kinds of groups**, such as students in a class. Use `groups=` with `SRMI.Group(index="class_id", sources=[...])`
      instead of `household=`. `sources=` lists the answers to use.

## Issue 3: Joint accounts

Couples with a joint account often report exactly the same interest. Two separate imputations almost never
give the same amount, however good the model is.

Add `shared="couple"`:

```python
srmi = SRMI(..., household=people, shared="couple")

srmi.add_two_part("interest", yn_var="has_interest")
```

SRMI looks for amounts that couples report identically more often than chance would explain. For those, it
imputes the first spouse's amount, then whether the second spouse's is the same, and a separate amount only
if it isn't.

## Issue 4: One answer for the whole household

A household gets SNAP or it doesn't. Everyone in it needs the same answer:

```python
srmi.add("snap", unit="hh")
```

SRMI imputes it once, on the row picked by `head=`, and copies it to everyone else. Here that's person 1, who is usually the
householder. Everyone else's earnings help to predict it, too.

## The full example

At the end, it checks that everyone in a household has the same SNAP answer, and that imputed couples have
joint accounts about as often as couples who reported.

=== "Code"
    ```python
    --8<-- "tutorials/srmi/add_4_households.py"
    ```

=== "Log"
    [View in separate window](../../tutorials/srmi/add_4_households.html){:target="_blank"}
    <iframe src="../../../tutorials/srmi/add_4_households.html"
        style="width: 100%; height: 800px; border: none;">
    </iframe>

**Next:** [Choosing Models](choosing-models.md)
