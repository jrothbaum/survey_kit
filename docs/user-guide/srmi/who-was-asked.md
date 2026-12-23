# 2. Universes and Allocation Flags

## Universes

`universe=` takes the name of a yes/no variable:

```python
srmi.add("hours", universe="worked")
```

It also takes an expression:

```python
srmi.add_two_part("retirement", yn_var="has_retirement", universe=c("age") >= 62)
srmi.add("tenure", universe=c("worked") & (c("age") >= 62))
```

(`c` is `pl.col`.)

People outside the universe are set to "no" and 0. To set them to something else, use
`no_value=` in `add()`.

**Universes that are imputed.** Whether someone worked can be imputed too. SRMI updates the
universe for hours each time it imputes `worked`. Add `worked` before the variables that use it.

**Skip patterns with several levels.** Give each variable the yes/no just above it:

```python
srmi.add("worked")
srmi.add("self_employed", universe="worked")
srmi.add("farm", universe="self_employed")
```

## Allocation flags

Use `missing=` to impute values that the file has already allocated. SRMI sets the flagged values
to missing and imputes them:

```python
df = df.with_columns(hours=c("HRSWK"))
srmi = SRMI(df, ...)
srmi.add("hours", missing=c("I_HRSWK") > 0)
```

Values that are null are always imputed.

`add_two_part` has a flag for the amount, `missing=`, and a flag for the yes/no, `yn_missing=`:

```python
srmi.add_two_part("earnings", yn_var="worked", missing=c("I_ERNVAL") > 0, yn_missing=c("I_ERNYN") > 0)
```

If the yes/no is missing, the amount is set to missing too. If `worked` is missing, so is every
variable with `worked` as its universe.

## Whole-supplement nonresponse

Use `missing=` in `SRMI()` for people whose whole supplement was imputed. It applies to every
variable you add:

```python
srmi = SRMI(df, ..., missing=c("FL_665") != 1)
```

## Recodes

You can recode a variable in the call instead of beforehand. `value=` is the recode for the
variable, and `yn=` is the recode for the yes/no:

```python
srmi.add_two_part(
    "earnings", yn_var="worked",
    value=c("ERN_VAL"), missing=c("I_ERNVAL") > 0,
    yn=c("ERN_YN") == 1, yn_missing=c("I_ERNYN") > 0,
)
```

## Check before you run

Each `add()` changes `srmi.df` right away, so you can see what will be imputed.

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
