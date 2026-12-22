# Convergence

SRMI iterates: each variable's model uses the other variables' latest imputed values. The
question is whether those values have settled, or are still moving.

## The numbers: `srmi.convergence()`

One row per iteration and variable, for the mean of the imputed values (or their standard
deviation, with `parameter="sd"`). Each implicate is one chain.

- **psrf** - R-hat, the rank-normalized split R-hat (as mice reports it). It compares the
  spread within each chain to the spread between chains; near 1 means the chains agree.
- **drift** - the chains' shared trend over the second half of the iterations, measured in
  between-implicate standard deviations. R-hat can't see chains that move together (they
  still agree with each other); drift can. Beyond about ±2, keep iterating.
- **ac** - the lag-1 autocorrelation.

`srmi.plot_convergence()` draws the traces, one line per implicate, by variable. Intermingled
lines with no trend are what you want.

<iframe src="../../../tutorials/srmi/diagnostics/convergence_trace.html"
    style="width: 100%; height: 700px; border: none;">
</iframe>

## More iterations

- `srmi.extend(n_iterations)` continues a finished run, in memory or after `SRMI.load()`.
- `n_iterations=SRMI.Convergence(min_iterations=10, max_iterations=50)` (or `"auto"`) runs at
  least `min_iterations`, then checks every `check_every` iterations and stops when every
  variable's R-hat is under a limit calibrated so that well-mixed chains pass 95% of the time.
  It stops at `max_iterations` with a warning if they don't. It needs at least 2 implicates.

Passing a check means no evidence the chains haven't mixed, not proof that they have - with a
handful of implicates the test has limited power.

## Walkthrough

=== "Code"
    ```python
    --8<-- "tutorials/srmi/diagnostics_convergence.py"
    ```

=== "Log"
    [View in separate window](../../tutorials/srmi/diagnostics_convergence.html){:target="_blank"}
    <iframe src="../../../tutorials/srmi/diagnostics_convergence.html"
        style="width: 100%; height: 800px; border: none;">
    </iframe>
