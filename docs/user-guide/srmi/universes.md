# Parents and Universes

Survey questions often depend on earlier answers. Only people who worked are asked whether
they were self-employed, and only the self-employed how much they made from it. When
"worked?" is imputed, its follow-ups have to agree with whatever was drawn.

`srmi.add(..., parent=, universe=)` sets these up, including the data. This page is how they
work, and how to do it with `Variable`s you build yourself.

## `parent=`

```python
Variable(impute_var="worked", ...)
Variable(impute_var="self_employed", parent="worked", ...)
Variable(impute_var="se_income", parent="self_employed", ...)
```

A variable with a parent:

- **is imputed only where the parent is True** - donors and recipients alike;
- **is set to its "no" value wherever the parent is False**, before each of its imputations -
  including people whose parent was just imputed False. The "no" value is False for a
  True/False column and 0 for a number; pass `no_value=` for anything else;
- **leaves its relatives out of the models**: each variable drops its ancestors (constant
  within its universe) and its descendants (defined only inside its universe) from its
  predictors. "worked" isn't predicted from "self-employed", which would give the answer away.

Chains need nothing more. Parents must come before their children in the variable list; a
child listed first is an error.

## Two-part variables

`Variable.two_part()` splits an amount with a pile of zeros into a y/n and the amount among
the yeses (see [Semicontinuous Variables](semicontinuous-variables.md)). The amount is the
y/n's child, and `parent=` makes the y/n itself a child of something else:

```python
df, wage_variables = Variable.two_part(
    df, "wages", model=["age", "sex", "education"], modeltype=Variable.ModelType.LightGBM,
    parameters=Parameters.LightGBM(), parent="worked",
)
```

## Fixed universes

A universe that doesn't depend on an imputed variable (retirement income for people 62 and
over, home value for owners) is just a sample condition:

```python
Variable(impute_var="retirement", sample=Variable.Sample(Where=nw.col("age") >= 62), ...)
```

Rows outside it aren't touched, so they should already hold their "not asked" value.

## Walkthrough

=== "Code"
    ```python
    --8<-- "tutorials/srmi/universes.py"
    ```

=== "Log"
    [View in separate window](../../tutorials/srmi/universes.html){:target="_blank"}
    <iframe src="../../../tutorials/srmi/universes.html"
        style="width: 100%; height: 800px; border: none;">
    </iframe>
