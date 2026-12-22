# Putting It All Together: A CPS ASEC-like Survey

Each page in "Building It Yourself" adds one piece. This one combines them on the synthetic
file those tutorials use, `survey_kit.tutorials.data.synthetic_survey()`, shaped like the
CPS ASEC: adults in households with spouse pointers, an earnings block, interest income,
retirement income, health insurance, household SNAP receipt, and replicate weights. Because
the data are synthetic, the true values are known, and the last step compares the estimates
to them.

## How the pieces combine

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

## I want to...

| I want to... | Use |
|---|---|
| impute a yes/no, an amount or a category | `Variable(modeltype=..., parameters=Parameters....)` ([variables and models](variables-and-models.md)) |
| impute a question only for people asked it (an imputed answer decides) | `Variable(parent="ern_yn")` |
| impute a question only for a fixed group (age 62+) | `Variable(sample=Variable.Sample(Where=...))` |
| impute an amount with many zeros | `Variable.two_part(df, ...)` |
| use other household members' values as predictors | `SRMI.Group(...)`, then `hh_oth_{v}` / `hh_tot_{v}` |
| link spouses | `SRMI.Group.pairs(unit=..., line=..., pointer=...)`, then `couple_oth_{v}` |
| keep joint accounts the same for both spouses | `detect_shared_values(...)`, then `Variable.shared_value(...)` |
| impute a household item once per household | `Variable(unit="hh")` |
| use a derived predictor | `Variable.Transforms(post=...)`, plus `exclude_first_iteration` if needed |
| keep a predictor out of one model | `Variable.Predictors(exclude=[...])` |
| better models for skewed amounts | `Parameters.LightGBM(quantiles=[...])`, `tune=True` ([LightGBM](lightgbm.md)) |
| weight the models | `SRMI.Defaults(weight=...)` |
| run implicates in parallel | `parallel=CallInputs.budget(...)` ([running](running-and-reviewing.md)) |
| iterate until the chains agree | `n_iterations=SRMI.Convergence()` ([convergence](diagnostics-convergence.md)) |
| add iterations to a finished run | `srmi.extend(n)`, or `SRMI.load(path).extend(n)` |
| get standard errors with imputation uncertainty | `mi_ses_from_function(...)` ([statistics](../statistics.md)) |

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
