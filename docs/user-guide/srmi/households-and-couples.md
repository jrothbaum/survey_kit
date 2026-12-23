# 3. Households and Couples

Use `groups=` to tell SRMI who is in the same household and who is a couple:

```python
groups = {
    "hh": SRMI.Group(index="h_seq", sources=["earnings"], representative=nw.col("line") == 1),
    "couple": SRMI.Group.pairs(unit="h_seq", line="line", pointer="spouse", sources=["earnings"]),
}
srmi = SRMI(df, ..., groups=groups, shared="couple")
```

A household is everyone with the same `index=`. A couple is two people in the same household,
where `pointer=` has the other person's line number.

## Other people's values as predictors

`sources=` lists the variables to use as predictors for other people. With earnings in
`sources=`, every model also has the spouse's earnings and the total earnings of the other
household members.

If both spouses' earnings are missing, one is imputed first and is then used to predict the
other's.

## Joint accounts

`shared="couple"` is for amounts that couples often report identically, such as interest from a
joint account. SRMI finds those amounts. For each one, it imputes the first spouse's amount, then
whether the second spouse's is the same, then the second spouse's amount if it isn't.

## Household variables

`unit="hh"` is for variables with one value per household, such as SNAP:

```python
srmi.add("snap", unit="hh")
```

It's imputed for the person chosen by `representative=`, here the householder, and copied to the
other household members.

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
