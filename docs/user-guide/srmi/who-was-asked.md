# 2. Who Was Asked, Codes and Flags

## Questions for some people only

`universe=` says who was asked. Everyone else gets "no" and 0, and isn't used in the model:

```python
srmi.add_two_part("retirement", yn_var="has_retirement", universe=c("age") >= 62)
```

(`c` is `pl.col`: `c("age") >= 62` means "where the age column is at least 62".)

Use `universe=` for things that are never missing, like age. Use `parent=` when it depends on
another question's answer, which may be imputed too.

## Codes and flags

Public files often use codes (1 = yes, 2 = no). They also fill in the missing answers, with a
flag that says so. Tell SRMI how to read each question and which answers were filled in. Those
are imputed again, using only what people reported:

```python
srmi.add_two_part(
    "earnings", yn_var="worked",
    yn=c("ERN_YN") == 1, yn_missing=c("I_ERNYN") > 0,
    value=c("ERN_VAL"), missing=c("I_ERNVAL") > 0,
)
srmi.add("hours", value=c("HRSWK"), missing=c("I_HRSWK") > 0, parent="worked")
```

| | What it says |
|---|---|
| `value=` | How to read the answer. By default, the column with the question's name |
| `missing=` | Where to impute it. Nulls are always imputed |
| `yn=`, `yn_missing=` | The same, for the yes/no of a two-part question |

If some people skipped the whole survey, say so once for every question, with
`SRMI(..., missing=...)`.

Each `add()` makes its columns right away, so you can look at `srmi.df` to check them before
you run anything.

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
