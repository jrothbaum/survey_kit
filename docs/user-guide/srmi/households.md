# How Households Work

People in the same household are related: spouses' earnings move together, couples often
hold one joint account, and some questions are asked once for the whole household. Groups let
the imputation use and keep those relationships.

[Households and Couples](households-and-couples.md) shows how to use them with `srmi.add()`,
which puts the features below in every model for you. This page is how they work, and how to
do it with `Variable`s you build yourself.

## Groups

```python
groups = {
    "hh": SRMI.Group(
        index="hh_id",
        sources=["earnings"],
        representative=nw.col("line") == 1,   # holds household-level variables
        total=True,
    ),
    "couple": SRMI.Group.pairs(unit="hh_id", line="line", pointer="spouse", sources=["earnings"]),
}
srmi = SRMI(df=df, variables=variables, index=["hh_id", "line"], groups=groups, ...)
```

For each source variable `v`, every row gets features built from the *other* members:

| Feature | Meaning |
|---|---|
| `{group}_oth_{v}` | sum of `v` over the other members (a count for a True/False `v`) |
| `{group}_tot_{v}` | sum over everyone (with `total=True`) |
| `{group}_n_oth` | how many other members there are |

Use them like any other predictor. SRMI refreshes them after each imputation of `v`, and
leaves a feature out of the first iteration until its `v` has been imputed.

`Group.pairs()` builds couples from a pointer to the spouse's line number. `members=` limits
who is summed over (e.g. only the parents in a family).

## Spouses drawn one at a time

When a variable's own features are in its model (`couple_oth_earnings` in the model for
`earnings`), a household's missing members are drawn in turn, and each draw sees the members
drawn before it. A couple with both spouses missing gets related values, not two independent
draws. This happens automatically; `within_unit=False` turns it off.

If a derived column must also update between those draws (say, a household total built by a
`post` transform), use `Variable.Transforms(post=..., post_between_draws=True)`.

## Joint accounts: `shared_value`

`detect_shared_values(df, groups, "couple", [...])` reports which amounts couples hold at
exactly the same value more often than chance. For those, `Variable.shared_value()` splits
the variable into three draws: the first spouse's amount, whether the second's is the same
(a joint account), and the second's amount when it isn't:

```python
df, (v_yn, v_amount) = Variable.two_part(df, "interest", model=..., parameters=...)
df, interest_draws = Variable.shared_value(df, v_amount, groups, "couple")
variables = [..., v_yn, *interest_draws]
```

## Household variables: `unit=`

```python
Variable(impute_var="snap", model=["hh_tot_earnings", "hh_n_oth"], unit="hh", ...)
```

A unit-level variable is fit and drawn on the group's representative rows only (here the
householder, with household totals as predictors), then copied to every member.

## Walkthrough

=== "Code"
    ```python
    --8<-- "tutorials/srmi/households.py"
    ```

=== "Log"
    [View in separate window](../../tutorials/srmi/households.html){:target="_blank"}
    <iframe src="../../../tutorials/srmi/households.html"
        style="width: 100%; height: 800px; border: none;">
    </iframe>
