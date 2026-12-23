# Transforms and Predictors

The settings on this page work the same in `srmi.add(...)` and in a `Variable` you build
yourself.

## Transforms

`Variable.Transforms` runs your own steps around a variable's imputation. Each step is a
narwhals or polars expression (anything `with_columns` takes), or a function that takes the
data and returns it:

```python
Variable(
    impute_var="earnings",
    ...,
    transforms=Variable.Transforms(
        pre=...,             # before each imputation of this variable
        post=(nw.col("earnings") + 1).log().alias("log_earnings"),   # after each one
        pre_initialize=...,  # once, before the first iteration
        post_finalize=...,   # once, after the last iteration (e.g. drop scratch columns)
    ),
)
```

A function goes in `Variable.PrePost.Function(my_function, parameters={...})`; it's called as
`my_function(df=df, **parameters)`.

A `post` transform is how a derived predictor stays current: recompute it from the variable
that changes it, and every later model sees the new values. With
`post_between_draws=True` it also runs between the members' draws within a household (see
[How Households Work](households.md)).

## Controlling predictors

`Variable.Predictors` adjusts a variable's model:

- `exclude=[...]` - keep columns out of this variable's model.
- `exclude_first_iteration=[...]` - leave columns out of iteration 1 only. In iteration 1,
  imputed variables that haven't been imputed yet are left out automatically. A derived column
  built from one of them (like `log_earnings` above) isn't known to be pending, so list it
  here. It adds to the automatic list.
- `require=[...]` - always keep these, whatever variable selection decides.

[`parent=`](universes.md) and [groups](households.md) do their own exclusions.

## Walkthrough

=== "Code"
    ```python
    --8<-- "tutorials/srmi/transforms.py"
    ```

=== "Log"
    [View in separate window](../../tutorials/srmi/transforms.html){:target="_blank"}
    <iframe src="../../../tutorials/srmi/transforms.html"
        style="width: 100%; height: 800px; border: none;">
    </iframe>
