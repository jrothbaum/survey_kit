# 5. A Whole Survey

This page imputes a synthetic file laid out like the CPS ASEC, then estimates means from it.

These are the variables:

```python
srmi.add_two_part("ern_val", yn_var="ern_yn")
srmi.add("ern_se", universe="ern_yn")
srmi.add("hrswk", universe="ern_yn")
srmi.add_two_part("int_val", yn_var="int_yn")
srmi.add_two_part("ret_val", yn_var="ret_yn", universe=c("a_age") >= 62)
srmi.add("hi_yn")
srmi.add("hfoodsp", unit="hh")
```

`bootstrap=SRMI.Bootstrap(index=["h_seq"])` resamples households instead of people.

The standard errors combine sampling error, from the replicate weights, with the uncertainty from
imputing, from the differences between implicates.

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

- **Check the run:** [Convergence](diagnostics-convergence.md) and
  [Imputation Quality](diagnostics-quality-propensity.md)
- **Production runs:** saving, resuming, and memory and CPU limits, in
  [Running](running-and-reviewing.md)
- **More control:** [A Whole Survey, With More Control](putting-it-together.md) adds custom
  steps and hand-built models
