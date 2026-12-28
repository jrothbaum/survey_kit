# 2. Who Was Asked

A blank in a survey file can mean two things: the person skipped the question, or they were never asked.
Only the first should be imputed. And in many public files there are no blanks at all, because someone has
already filled them in.

This page covers both. The people a question applies to are called its **universe**.

## Issue 1: The question wasn't asked of everyone

Only workers are asked about hours, and in our survey only people 62 and over are asked about retirement
income. Say so with `universe=`, which can be a yes/no variable or a condition:

```python
import polars as pl

c = pl.col

srmi.add_two_part("earnings", yn_var="worked")
srmi.add("hours", universe="worked")
srmi.add_two_part("retirement", yn_var="has_retirement", universe=c("age") >= 62)
```

You can combine them:

```python
srmi.add("job_tenure", universe=c("worked") & (c("age") >= 62))
```

Or use any other condition, such as a question that was only asked after a "no":

```python
srmi.add("public_housing", universe=c("renter"))
srmi.add("reduced_rent", universe=c("renter") & ~c("public_housing"))
```

People outside the universe get 0, or False for a yes/no variable. For another value, such as -1, use
`no_value=-1`.

**Why not leave it out?** Without a universe, SRMI would treat the zeros of people who didn't work as
real answers about hours. Then:

- Someone could be imputed as not working, but 40 hours a week.
- A worker who skipped the hours question could be given the 0 hours of someone who didn't work.
- Hours would give away who worked, so the model for `worked` would ignore age, education and everything
  else.

## Issue 2: Whether they were asked is also missing

If someone didn't say whether they worked, you don't know if they should have hours. SRMI imputes
`worked` first, and then hours only if they were imputed as working.

You only have to add `worked` before the variables that depend on it.

??? note "What happens when the answer changes between iterations?"
    SRMI goes through the variables several times, so someone can be imputed as not working the first
    time and working the second. Their hours are still 0 at that point, which would make their predicted
    earnings much too low.

    SRMI avoids this by temporarily giving them the earnings and hours of the worker they were matched to.
    Each is then imputed properly when its turn comes.

## Issue 3: Questions that follow from other questions

Workers are asked if they were self-employed, and the self-employed are asked if they had a farm. Give
each variable the question just before it:

```python
srmi.add("worked")
srmi.add("self_employed", universe="worked")
srmi.add("farm", universe="self_employed")
```

You don't need to mention `worked` for `farm`. Someone who didn't work can't be self-employed.

## Issue 4: The file has already been imputed { #allocation-flags }

Public files often have no missing values, only flags for the ones that were filled in, called allocation
flags. If you leave those values in, SRMI will learn from them as if people had reported them.

`missing=` says which values to throw out and impute again. In these examples, the flags are the columns
that start with `I_`:

```python
srmi.add("hours", universe="worked", missing=c("I_HOURS") > 0)
```

With `add_two_part()`, `missing=` is for the amount and `yn_missing=` is for the yes/no variable:

```python
srmi.add_two_part(
    "earnings",
    yn_var="worked",
    missing=c("I_ERNVAL") > 0,
    yn_missing=c("I_ERNYN") > 0,
)
```

Null values are always imputed, flagged or not.

## Issue 5: Some people didn't answer anything

Some people skip a whole section, and all of their answers are filled in. Rather than flag each variable,
put the condition in `SRMI()`, and it applies to every variable you add:

```python
srmi = SRMI(..., missing=c("answered_income_section") == 2)
```

## Check before you run

`srmi.df` is updated as you add variables. This shows how many values will be imputed:

```python
srmi.df.select(c("worked", "earnings", "hours").null_count())
```

If a number is much larger than the number of people who skipped the question, you probably forgot a
universe. `srmi.pre_check()` looks for forgotten universes too. See
[Before you run](running-and-reviewing.md#before-you-run).

## The full example

This starts from a made-up public file, with 1 and 2 for yes and no, every blank filled in, and flags for
the values that were.

=== "Code"
    ```python
    --8<-- "tutorials/srmi/add_2_who_was_asked.py"
    ```

=== "Log"
    [View in separate window](../../tutorials/srmi/add_2_who_was_asked.html){:target="_blank"}
    <iframe src="../../../tutorials/srmi/add_2_who_was_asked.html"
        style="width: 100%; height: 800px; border: none;">
    </iframe>

**Next:** [Categories](categories.md)
