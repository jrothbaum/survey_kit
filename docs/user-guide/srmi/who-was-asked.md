# 2. Universes and Allocation Flags

## Universes

| The universe depends on | Use | Example |
|---|---|---|
| another imputed variable | `parent=` | hours, for workers |
| anything else | `universe=` | retirement income, for people 62 and over |

```python
srmi.add_two_part("retirement", yn_var="has_retirement", universe=c("age") >= 62)
```

(`c` is `pl.col`.) People out of universe get "no" and 0 (`add()` takes `no_value=` for anything
else). They aren't donors and aren't in the model.

A parent's universe can change between iterations, because the parent is imputed too. SRMI
keeps the children consistent with it.

## Allocation flags

Public-use files usually arrive with item nonresponse already allocated, and a flag for each
allocated value. Recode the variables as you normally would, then pass the flags. Flagged
values are cleared and imputed again, and are never used as donors:

```python
df = df.with_columns(
    worked=c("ERN_YN") == 1,
    earnings=c("ERN_VAL"),
    hours=c("HRSWK"),
)
srmi = SRMI(df, ...)
srmi.add_two_part("earnings", yn_var="worked", missing=c("I_ERNVAL") > 0, yn_missing=c("I_ERNYN") > 0)
srmi.add("hours", parent="worked", missing=c("I_HRSWK") > 0)
```

- `missing=` is where to impute, in addition to nulls. `yn_missing=` is the same for receipt.
- If receipt is missing, so is the amount. If a parent is missing, so are its children, even
  where the file has an allocated value for them.
- For whole-supplement nonresponse, `SRMI(..., missing=...)` clears every variable you add on
  those records. In the CPS ASEC, that's `missing=c("FL_665") != 1`.

The recodes can go in the call instead. `value=` is the recode for the variable, and `yn=` is
the recode for receipt:

```python
srmi.add_two_part(
    "earnings", yn_var="worked",
    value=c("ERN_VAL"), missing=c("I_ERNVAL") > 0,
    yn=c("ERN_YN") == 1, yn_missing=c("I_ERNYN") > 0,
)
```

Each `add()` updates `srmi.df` right away, so you can tabulate what will be imputed before you
run anything.

## Walkthrough

=== "Code"
    ```python
    --8<-- "tutorials/srmi/add_2_who_was_asked.py"
    ```

=== "Log"
    [View in separate window](../../tutorials/srmi/add_2_who_was_asked.html){:target="_blank"}
    <iframe src="../../../tutorials/srmi/add_2_who_was_asked.html"
        style="width: 100%; height: 800px; border: none;">
    </iframe>

**Next:** [Households and Couples](households-and-couples.md)
