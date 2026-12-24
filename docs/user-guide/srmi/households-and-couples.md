# 3. Households and Couples

People who live together are alike. Someone's earnings are related to their spouse's, couples share bank
accounts, and some answers are about the whole household. If you impute each person as if they lived alone,
the couples and households in your completed file won't look like real ones, and neither will anything you
calculate from them, such as household income or poverty.

## Issue 1: SRMI doesn't know who lives together

Tell it with `groups=`:

```python
import narwhals as nw

srmi = SRMI(
    ...,
    groups={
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
    },
)
```

The names `hh` and `couple` are up to you.

`Group` puts everyone with the same `household_id` together. `Group.pairs` matches spouses. Each person has
the person number of their spouse, or 0 if they don't have one:

| household_id | person_number | spouse_number | |
|---|---|---|---|
| 1 | 1 | 2 | Married to person 2 |
| 1 | 2 | 1 | Married to person 1 |
| 1 | 3 | 0 | No spouse |

To include unmarried partners, use a column with their partner's number instead.

## Issue 2: Spouses' answers are related

`sources=` lists the answers that are useful to know about the other people in the group. With earnings in
both groups above, two things are added to every model:

- the earnings of the person's spouse
- the total earnings of everyone else in the household

So a spouse's earnings help to predict someone's insurance and SNAP, as well as their own earnings.

If both spouses skipped the question, SRMI imputes one first and uses that value to predict the other. The two are
then related, as they are for couples who answered.

## Issue 3: Joint accounts

Couples with a joint account often report exactly the same interest. Two separate imputations almost never
give the same amount, however good the model is.

Add `shared="couple"`:

```python
srmi = SRMI(..., groups=groups, shared="couple")

srmi.add_two_part("interest", yn_var="has_interest")
```

SRMI looks for amounts that couples report identically more often than chance would explain. For those, it
imputes the first spouse's amount, then whether the second spouse's is the same, and a separate amount only
if it isn't. It checks the amounts you list in `sources=` for couples.

## Issue 4: One answer for the whole household

A household gets SNAP or it doesn't. Everyone in it needs the same answer:

```python
srmi.add("snap", unit="hh")
```

SRMI imputes it once, on the row picked by `representative=`, and copies it to everyone else. Here that's
person 1, who is usually the householder.

## The full example

At the end, it checks that everyone in a household has the same SNAP answer, and that imputed couples have
joint accounts about as often as couples who reported.

=== "Code"
    ```python
    --8<-- "tutorials/srmi/add_3_households.py"
    ```

=== "Log"
    [View in separate window](../../tutorials/srmi/add_3_households.html){:target="_blank"}
    <iframe src="../../../tutorials/srmi/add_3_households.html"
        style="width: 100%; height: 800px; border: none;">
    </iframe>

**Next:** [Choosing Models](choosing-models.md)
