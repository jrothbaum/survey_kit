# Weights, Saving & Warnings

## Survey weights

To use a survey weight, give its column name in `SRMI.Defaults`:

```python
srmi = SRMI(
    df=df,
    variables=variables,
    index=["person_id"],
    defaults=SRMI.Defaults(weight="weight"),
    replication=SRMI.Replication(n_implicates=5, n_iterations=5),
)
```

The models and the summary statistics for each imputed variable are then weighted.

## Saving and resuming

Give the imputation a folder to save to:

```python
storage=SRMI.Storage(path_model="/data/imputation/my_run")
```

Progress is saved after each iteration. If a run is interrupted, load it and run it again to
pick up where it left off:

```python
srmi = SRMI.load("/data/imputation/my_run")
srmi.run()
```

To start over from scratch instead, use `SRMI.Storage(path_model=..., force_start=True)`,
which deletes anything saved in that folder.

To get a run's completed data again later, load it the same way and read
`srmi.df_implicates`.

## Reviewing warnings

Long imputations write a lot to the log. Anything that needs your attention, like a model
that couldn't be fit the usual way or chains that haven't converged, is also collected in one
place:

```python
srmi.warnings()
```

This returns a table with the implicate, iteration, and variable each warning came from, and
the message. All the warnings are also repeated at the end of the log when the run finishes,
and they're saved with the model, so they're still there after `SRMI.load()`.
