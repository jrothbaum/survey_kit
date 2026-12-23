# A Whole Survey, With More Control

The file from [A Whole Survey](impute-a-survey.md), still set up mostly with `srmi.add()`, but
with a model for each variable, a derived predictor, a hand-built `Variable`, and a run that's
saved, has CPU and memory limits, and iterates until it converges.

`add()` and hand-built `Variable`s mix freely, because `add()` only makes `Variable`s and puts
them in `srmi.variables`. Use `add()` for most variables and build the exceptions yourself.

## I want to...

| I want to... | With `add()` | By hand |
|---|---|---|
| impute a yes/no, an amount or a category | `srmi.add("insured")` | `Variable("insured", model=[...], modeltype=..., parameters=...)` ([variables and models](variables-and-models.md)) |
| choose the model | `modeltype=`, `parameters=`, `model=` | the same |
| restrict the universe by an imputed yes/no | `universe="worked"` | `parent="worked"` ([parents and universes](universes.md)) |
| restrict it by anything else | `universe=c("age") >= 62` | `sample=Variable.Sample(Where=...)` |
| impute an amount with many zeros | `srmi.add_two_part(...)` | `Variable.two_part(df, ...)` |
| use other household members' values as predictors | `SRMI(groups=...)` | that, then `hh_oth_{v}` or `couple_oth_{v}` in `model=` ([households](households.md)) |
| keep joint accounts identical | `SRMI(shared="couple")` | `detect_shared_values(...)`, then `Variable.shared_value(...)` |
| impute once per household | `unit="hh"` | the same |
| recompute a derived variable, or apply edits, before or after | `transforms=Variable.Transforms(pre=..., post=...)` | the same ([transforms](transforms.md)) |
| keep a predictor out of one model | `predictors=Variable.Predictors(exclude=[...])` | the same |
| match donors on the whole distribution, for skewed amounts | `parameters=Parameters.LightGBM(quantiles=[...])`, or `tune=True` | the same ([LightGBM](lightgbm.md)) |

(`add_two_part()` takes the settings `Variable.two_part()` does, which don't include
`transforms=` or `predictors=`. Set those on the variables it adds to `srmi.variables`.)

For the whole run, with either:

| I want to... | Use |
|---|---|
| set CPU and memory limits | `parallel=CallInputs.budget(...)` ([running](running-and-reviewing.md)) |
| iterate until the chains mix | `n_iterations=SRMI.Convergence()` ([convergence](diagnostics-convergence.md)) |
| add iterations to a finished run | `srmi.extend(n)`, or `SRMI.load(path).extend(n)` |
| get standard errors with imputation uncertainty | `mi_ses_from_function(...)` ([statistics](../statistics.md)) |

## If you build variables by hand

`add()` takes care of these for you:

1. **Variables run in list order.** A [parent](universes.md) must come before its children;
   SRMI raises an error otherwise. Put a y/n before its amount (`two_part` does this for you).
2. **Parents and universes handle their own predictors.** A variable's ancestors and
   descendants are dropped from each other's models, so `ern_yn` isn't predicted from
   earnings.
3. **[Group](households.md) features exist from the start.** `{group}_oth_{v}`,
   `{group}_tot_{v}` and `{group}_n_oth` are kept current as `v` is imputed. They are left out
   of iteration 1 until `v` has been imputed.
4. **A variable's own group feature in its model means drawing one member at a time.** With
   `couple_oth_ern_val` in the model for `ern_val`, a couple with both spouses missing is drawn
   one spouse at a time, the second seeing the first's draw.
5. **Helpers that build several variables return `(df, variables)`.** `two_part` and
   `shared_value` add helper columns: pass the returned `df` to SRMI. Give `shared_value` the
   amount variable from `two_part`, and use its draws in place of that amount.
6. **Household items use household predictors.** A `unit="hh"` variable is fit and drawn on
   the representative rows and copied to the other members, so its model should use household
   totals (`hh_tot_*`) or the representative's own columns.
7. **Derived predictors need a [transform](transforms.md).** Recompute a column like log
   earnings with `Transforms(post=...)` on its source. If a variable imputed earlier uses it,
   add it to `Predictors(exclude_first_iteration=[...])`, since it's still missing in
   iteration 1. If it must update between members' draws, add `post_between_draws=True`.

## Walkthrough

=== "Code"
    ```python
    --8<-- "tutorials/srmi/putting_it_together.py"
    ```

=== "Log"
    [View in separate window](../../tutorials/srmi/putting_it_together.html){:target="_blank"}
    <iframe src="../../../tutorials/srmi/putting_it_together.html"
        style="width: 100%; height: 800px; border: none;">
    </iframe>
