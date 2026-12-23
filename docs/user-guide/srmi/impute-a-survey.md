# 5. A Whole Survey

Everything so far, on one survey: earnings and follow-ups for workers, interest that couples
hold jointly, retirement income asked at 62 and over, health insurance, and SNAP asked once
per household. Then estimates, with standard errors that include both the survey's sampling
and the uncertainty from imputing.

This is the whole setup of the questions:

```python
srmi.add_two_part("ern_val", yn_var="ern_yn")
srmi.add("ern_se", parent="ern_yn")
srmi.add("hrswk", parent="ern_yn")
srmi.add_two_part("int_val", yn_var="int_yn")
srmi.add_two_part("ret_val", yn_var="ret_yn", universe=c("a_age") >= 62)
srmi.add("hi_yn")
srmi.add("hfoodsp", unit="hh")
```

## Walkthrough

=== "Code"
    ```python
    --8<-- "tutorials/srmi/impute_a_survey.py"
    ```

=== "Log"
    [View in separate window](../../tutorials/srmi/impute_a_survey.html){:target="_blank"}
    <iframe src="../../../tutorials/srmi/impute_a_survey.html"
        style="width: 100%; height: 800px; border: none;">
    </iframe>

## What next?

- **Did it work?** [Convergence](diagnostics-convergence.md) and
  [Imputation Quality](diagnostics-quality-propensity.md)
- **Save a long run, resume it, or use less of the machine:**
  [Running](running-and-reviewing.md)
- **More control:** [Variables and Models](variables-and-models.md) shows what each `add()`
  builds, and how to change any part of it
