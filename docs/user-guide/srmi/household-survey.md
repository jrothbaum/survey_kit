# Example: A Household Survey

This puts the pieces together on the synthetic file the other "building it yourself"
tutorials use, `survey_kit.tutorials.data.synthetic_survey()`, shaped like the CPS ASEC:
households of adults with spouse pointers, an earnings block, interest income, retirement
income, health insurance, household SNAP receipt, and replicate weights. Because the data are
synthetic, the true values are known, and the last step compares the estimates to them.

The imputation:

- **worked** (`ern_yn`), then **self-employed** (`ern_se`), **hours** (`hrswk`) and
  **earnings** (`ern_val`) only for people who worked - `parent="ern_yn"`
- earnings use LightGBM quantile models and the spouse's earnings, so couples with both
  spouses missing are drawn one spouse at a time
- **interest** is two-part (`int_yn`, `int_val`), with joint accounts shared by couples -
  `two_part` and `shared_value`
- **retirement income** (`ret_yn`, `ret_val`) only for people 62 and over -
  `Sample(Where=...)`, then `parent="ret_yn"`
- **health insurance** (`hi_yn`)
- **SNAP** (`hfoodsp`) is a household item - `unit="hh"`, imputed on the householder
- weighted, 3 implicates run in parallel within a CPU and memory budget

Then weighted means with standard errors that combine the replicate weights (sampling
uncertainty) and the implicates (imputation uncertainty) - see the
[Statistics guide](../statistics.md).

## Walkthrough

=== "Code"
    ```python
    --8<-- "tutorials/srmi/household_survey.py"
    ```

=== "Log"
    [View in separate window](../../tutorials/srmi/household_survey.html){:target="_blank"}
    <iframe src="../../../tutorials/srmi/household_survey.html"
        style="width: 100%; height: 800px; border: none;">
    </iframe>
