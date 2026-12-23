# 3. Households and Couples

People in a household have a lot in common, so their answers help predict each other's.
`groups=` says who goes together:

```python
groups = {
    "hh": SRMI.Group(index="h_seq", sources=["earnings"], representative=nw.col("line") == 1),
    "couple": SRMI.Group.pairs(unit="h_seq", line="line", pointer="spouse", sources=["earnings"]),
}
srmi = SRMI(df, ..., groups=groups, shared="couple")
```

Then:

- **Other people's answers are used.** Every question is predicted from the spouse's and the
  household's answers to the questions in `sources=`. If both spouses' earnings are missing,
  one is drawn first, and the other's takes it into account.
- **One answer for the household.** `srmi.add("snap", unit="hh")` imputes it for the
  householder (`representative=`) and gives everyone else the same answer.
- **Joint accounts stay joint.** With `shared="couple"`, SRMI checks which amounts spouses
  often report identically, and imputes them the same way.

If you add a question and other people's answers to it should matter, add its name to
`sources=`.

An unmarried partner can count as a spouse: `pointer=` is any column with the other person's
line number.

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

**Next:** [Choosing Models](choosing-models.md). For how these work underneath, see
[How Households Work](households.md).
