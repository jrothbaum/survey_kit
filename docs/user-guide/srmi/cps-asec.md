# 9. A Real Survey: the CPS

The Census Bureau fills in missing answers in the CPS ASEC, the survey behind the official income and poverty
statistics, by copying one from a similar person. This example sets some of those answers back to missing and imputes
five plausible values for each.

It uses 5% of households, and takes about a minute and a half once the file has been downloaded. The data come from a
separate package:

```bash
pip install git+https://github.com/jrothbaum/survey_kit_data
```

=== "Code"
    ```python
    --8<-- "tutorials/srmi/cps_asec.py"
    ```

=== "Log"
    [View in separate window](../../tutorials/srmi/cps_asec.html){:target="_blank"}
    <iframe src="../../../tutorials/srmi/cps_asec.html"
        style="width: 100%; height: 800px; border: none;">
    </iframe>

## What `pre_check()` found

**Whether you worked (`ERN_YN`) is almost perfectly predicted** by whether you work now (`PEMLR`). That's a real
relationship, so there's nothing to change.

**Capital gains (`CAP_YN`) are missing something:**

> The model for CAP_YN can't tell a no from being outside its universe (sp_CAP_YN: 0 for both), and it matters. Share with
> a yes: 10% if the partner is a no, and 28% if outside the universe. To tell them apart, add partner_variables=["DIV_YN"].

Only people with dividends were asked about capital gains. So a spouse's 0 can mean "no gains" or "not asked", and those
say different things about you. The fix is to do what it suggests:

```python
srmi.add_two_part("CAP_VAL", yn_var="CAP_YN", universe="DIV_YN", partner_variables=["DIV_YN"])
```

## What changed

For the people whose whole questionnaire was filled in:

| | People who answered | Census's values | These |
|---|---|---|---|
| Worked last year | 64% | 65% | 66% |
| Hours a week, if worked | 38.2 | 38.8 | 37.7 |
| Worked all 52 weeks, if worked | 79% | 81% | 77% |
| Has dividends | 14% | 15% | 11% |
| Household gets SNAP | 10% | 12% | 13% |
| Correlation between spouses, has dividends | 0.55 | 0.09 | 0.60 |

The averages are close either way. The difference is in how answers go together: spouses who answered usually both have
dividends or both don't. That's nearly lost in Census's values, and kept in these, because each spouse's answer helps to
predict the other's.

For estimates and standard errors from the completed files, see [A Whole Survey](impute-a-survey.md).
