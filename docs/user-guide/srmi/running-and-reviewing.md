# 6. Running and Checking

A test run takes a minute. A real one, with many variables, 5 or more completed files and 10 or more
iterations, can take hours. This page covers how to run it safely, and how to tell whether to trust it.

## Before you run

`pre_check()` looks for predictors that (nearly) perfectly predict a variable, which could be a sign of a modeling
issue. Call it once you've added the variables:

```python
srmi.pre_check()
```

It takes a few seconds, and returns a table with one row for each possible problem: the variable, the predictors
behind it, and what to do. If the table is empty, it didn't find any. There are two usual causes:

- **A forgotten skip pattern.** Only people who work were asked their hours, so hours tell you exactly who
  works. That's no help for the people who didn't answer. Set `universe=`, as in
  [Who Was Asked](who-was-asked.md)
- **A column calculated from the variable**, such as the log of earnings. Leave it out of that variable's model.

With `SRMI.Household`, it also looks for **partners who weren't asked**. Say you only ask people with their own insurance
whether they get a subsidy. In the model, a partner without insurance looks the same as one who said no. If that makes a
difference, it suggests what to add: `partner_variables=["insured"]`.

If you set `auto_group_categoricals=False`, it also lists predictors with many small categories, such as detailed
occupations. See [Categories](categories.md#issue-4-a-predictor-has-hundreds-of-categories).

It doesn't change anything, so if a predictor belongs there, you can ignore it. `run()` doesn't do this check for you.

To see how well your models do before a long run, hide some answers you know and impute them. That's one call,
`srmi.validate()`: see [Validation](validation.md).

## While it runs

`run()` prints how far along it is, and any warnings at the end:

```
Imputing 3 variable(s): 5 implicates, 10 iterations. The logs are in output/income.srmi/logs
  5 of 50 iterations done (0:02)
  10 of 50 iterations done (0:02)
  ...
```

The details, such as the model for each variable, are in the logs folder: `run.log`, and a folder for each completed
file. To print them too, with summary tables for every variable, use `SRMI(..., verbose=True)`.

## Issue 1: You don't want to lose a long run

Give the run a folder. SRMI saves its progress there after every iteration:

```python
srmi = SRMI(..., path_model="output/income")
```

If it's interrupted, load it and carry on from where it stopped:

```python
srmi = SRMI.load("output/income")
srmi.run()
```

If you change the variables or settings, use a new folder. SRMI stops with an error if you start a new run in a
folder that already has one. To delete what's there and start over, replace `path_model=` with
`storage=SRMI.Storage(path_model="output/income", force_start=True)`.

Without a folder, the run is saved in a temporary one that only you can open. survey_kit deletes those once they're a
week old, and your system may do it sooner. To choose where they go, such as for confidential data:

```python
from survey_kit import config

config.path_temp_files = "/projects/survey/temp"
```

With `config.require_path_temp_files = True`, a run stops with an error if you haven't chosen a folder.

## Issue 2: It uses too much of the computer

The completed files are made at the same time, with the CPUs split evenly among them. If you run more than one
imputation at once, or share the computer, set limits, or they'll slow each other down:

```python
from survey_kit.orchestration.utilities import CallInputs

srmi = SRMI(
    ...,
    parallel=CallInputs.budget(max_cpus=8, max_mem_in_mb=12_000, mem_per_job_mb=3_000),
)
```

This runs as many at once as fit in 8 CPUs and 12 GB, and stops any that uses more than 3 GB. To run them
one at a time, use `parallel=False`.

Each completed file is made by one process, from the first iteration to the last. If its memory use keeps growing during
a long run, start a new process for each iteration with `parallel=SRMI.Parallel(iterations_per_job=1)`. It's slower,
but the results are the same.

## Issue 3: Did it work?

Check these after every run:

```python
srmi.warnings()

first = srmi.df_implicates[0].lazy().collect()
first.select(c("insured", "worked", "earnings", "hours").null_count())
```

If a model fails, `run()` stops with an error that says which variable it was. `warnings()` lists smaller problems,
such as a model that couldn't be estimated the usual way. Missing values usually mean that you forgot to add a
variable.

## Issue 4: Has it settled?

SRMI goes through the variables several times because each one helps to predict the others. If you stop too
early, the imputed values still depend on where they started.

```python
srmi.plot_convergence()
```

This shows the average of the imputed values after each iteration, with a line for each completed file. The
lines should cross each other and have no trend, up or down:

<iframe src="../../../tutorials/srmi/diagnostics/convergence_trace.html"
    style="width: 100%; height: 700px; border: none;">
</iframe>

`srmi.convergence()` has the same thing in numbers, for each variable and iteration:

| Column | What it measures | What you want |
|---|---|---|
| `psrf` | Whether the completed files agree with each other (also called R-hat) | Close to 1 |
| `drift` | Whether they're all still moving in the same direction | Between -2 and 2 |
| `ac` | How much each iteration depends on the last | Close to 0 |

With only a few iterations or completed files, these numbers jump around, so look at the plot too.

If it hasn't settled, keep going. This continues the run up to 20 iterations in total:

```python
srmi.extend(20)
```

Or let SRMI decide when to stop:

```python
srmi = SRMI(..., n_iterations=SRMI.Convergence(min_iterations=10, max_iterations=50))
```

## Issue 5: Do the values look reasonable?

Compare imputed values to reported ones:

```python
srmi.plot_imputation_quality("hours")
```

<iframe src="../../../tutorials/srmi/diagnostics/quality_density.html"
    style="width: 100%; height: 650px; border: none;">
</iframe>

They don't have to match. If older people are more likely to skip the question, the imputed values *should*
look more like older people's. What you're looking for is a difference you can't explain.

`plot_propensity()` is a fairer comparison. It compares people who were about equally likely to skip the
question, so differences are harder to explain away:

```python
srmi.plot_propensity("hours")
```

<iframe src="../../../tutorials/srmi/diagnostics/propensity_density.html"
    style="width: 100%; height: 650px; border: none;">
</iframe>

## The full example

=== "Code"
    ```python
    --8<-- "tutorials/srmi/add_6_running_and_checking.py"
    ```

=== "Log"
    [View in separate window](../../tutorials/srmi/add_6_running_and_checking.html){:target="_blank"}
    <iframe src="../../../tutorials/srmi/add_6_running_and_checking.html"
        style="width: 100%; height: 800px; border: none;">
    </iframe>

**Next:** [A Whole Survey](impute-a-survey.md)
