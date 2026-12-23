# 3. Households and Couples

Imputing people independently weakens the relationships within households: spouses' earnings
become less correlated, and joint accounts stop matching. `groups=` keeps them:

```python
groups = {
    "hh": SRMI.Group(index="h_seq", sources=["earnings"], representative=nw.col("line") == 1),
    "couple": SRMI.Group.pairs(unit="h_seq", line="line", pointer="spouse", sources=["earnings"]),
}
srmi = SRMI(df, ..., groups=groups, shared="couple")
```

- **Other members' values as predictors.** For each variable in `sources=`, every model gets
  the sum over the other members (`hh_oth_earnings`) and the spouse's value
  (`couple_oth_earnings`), updated as they're imputed.
- **Couples drawn in turn.** If both spouses' earnings are missing, one is drawn first and the
  other is drawn conditional on it.
- **Joint accounts.** With `shared="couple"`, SRMI finds the amounts that spouses report
  identically more often than chance. For those it imputes whether the second spouse's amount
  is the same as the first's, and a separate amount only if it isn't.
- **Household variables.** `srmi.add("snap", unit="hh")` models and imputes one record per
  household, the `representative=`, and copies the value to the other members.

`pointer=` is the line number of the other person. To treat unmarried partners as couples, use
a column that has the spouse's line number or the partner's.

When you add a variable that's correlated within households, add it to `sources=` too.

## Walkthrough

=== "Code"
    ```python
    --8<-- "tutorials/srmi/add_3_households.py"
    ```

=== "Log"
    [View in separate window](../../tutorials/srmi/add_3_households.html){:target="_blank"}
    <iframe src="../../../tutorials/srmi/add_3_households.html"
        style="width: 100%; height: 800px; border: none;">
    </iframe>

**Next:** [Choosing Models](choosing-models.md). For the details, see
[How Households Work](households.md).
