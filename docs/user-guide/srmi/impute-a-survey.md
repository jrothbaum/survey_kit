# 5. A Whole Survey

A synthetic file shaped like the CPS ASEC, imputed end to end: earnings with follow-ups for
workers, interest with joint accounts, retirement income for people 62 and over, health
insurance, and household SNAP receipt. It ends with estimates whose standard errors combine
replicate weights with the variance between implicates (Rubin's rules).

The variables take seven lines:

```python
srmi.add_two_part("ern_val", yn_var="ern_yn")
srmi.add("ern_se", parent="ern_yn")
srmi.add("hrswk", parent="ern_yn")
srmi.add_two_part("int_val", yn_var="int_yn")
srmi.add_two_part("ret_val", yn_var="ret_yn", universe=c("a_age") >= 62)
srmi.add("hi_yn")
srmi.add("hfoodsp", unit="hh")
```

The run also resamples whole households in the bootstrap, with
`bootstrap=SRMI.Bootstrap(index=["h_seq"])`, since members of a household aren't independent.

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
