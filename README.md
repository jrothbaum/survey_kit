# Survey Kit

Tools for addressing missing data problems (nonresponse bias and item missingness) including extremely fast calibration weighting and machine learning-based imputation.

A furlough project inspired by the code used for the U.S. Census Bureau for the [National Experimental Wellbeing Statistics (NEWS)](https://www.census.gov/data/experimental-data-products/national-experimental-wellbeing-statistics.html) project.

## Quick start

### Fill in missing answers

`df` has one row per person, with nulls where someone skipped a question. Say how each question was asked, and
survey_kit picks the models (gradient boosting, by default) and keeps the answers consistent with each other:

```python
from survey_kit.imputation.srmi import SRMI

srmi = SRMI(
    df,
    index="person_id",
    weight="weight_0",
    predictors=["age", "sex", "education"],
    n_implicates=5,
    n_iterations=10,
)
srmi.add_two_part("earnings", yn_var="worked")  # did you work? how much did you earn?
srmi.add("hours", universe="worked")            # only asked of people who worked
srmi.run()

completed = srmi.df_implicates                  # 5 completed files
```

Nobody has hours without a job, and `add_two_part()` sets earnings to 0 for people who didn't work. There are also
options for [households and couples](https://jrothbaum.github.io/survey_kit/user-guide/srmi/households-and-couples/).

[Imputation guide](https://jrothbaum.github.io/survey_kit/user-guide/srmi/)

### Get standard errors that account for it

This estimates each mean in all 5 files, and combines them with Rubin's rules. The replicate weights (`weight_1` to
`weight_40`) cover the survey's sampling error:

```python
from survey_kit.statistics.calculator import StatCalculator
from survey_kit.statistics.multiple_imputation import mi_ses_from_function
from survey_kit.statistics.replicates import Replicates
from survey_kit.statistics.statistics import Statistics

estimates = mi_ses_from_function(
    delegate=StatCalculator,
    df_implicates=completed,
    arguments=dict(
        statistics=Statistics(stats=["mean"], columns=["worked", "earnings", "hours"]),
        replicates=Replicates(weight_stub="weight_", n_replicates=40, bootstrap=True),
    ),
    join_on=["Variable"],
)
estimates.print()
```

For regressions, use statsmodels, pyfixest, R or Stata in the same way, with the [regression adapters](https://jrothbaum.github.io/survey_kit/user-guide/adapters/).

[Statistics guide](https://jrothbaum.github.io/survey_kit/user-guide/statistics/)

### Weight a sample to match a population

This adjusts the sample's weights to match the population's age groups by sex, and changes them as little as possible
(entropy balancing):

```python
from survey_kit.calibration.calibration import Calibration
from survey_kit.calibration.moment import Moment

targets = Moment(df=population, formula="~C(age_group):C(sex)", weight="weight")

calibration = Calibration(df=sample, moments=targets, weight="weight", final_weight="weight_new")
calibration.run()

sample = calibration.get_final_weights(sample)
```

[Calibration guide](https://jrothbaum.github.io/survey_kit/user-guide/calibration/)

The full script, with made-up data, is [tutorials/quick_start.py](https://github.com/jrothbaum/survey_kit/blob/master/tutorials/quick_start.py).

## Installation
```bash
uv add survey-kit
# or
pip install survey-kit
```

Running regressions with multiply imputed data (below) can be easier with the tools noted below, but they are not added as dependencies by default. Add only what you use:
```bash
uv add "survey-kit[pyfixest]"    # or [statsmodels], [linearmodels], [polars-ds], [r], [stata]
uv add "survey-kit[all-stats]"   # everything at once
```

For R and Stata, there's some additional setup you need to do to get them working with python. See [rpy2's installation instructions](https://rpy2.github.io/doc/latest/html/overview.html) and [pystata's documentation](https://www.stata.com/python/pystata/).


### Older Linux (e.g., RHEL 7)

Many dependencies (mkl, pyarrow, lightgbm, numba, igraph, ...) have stopped publishing wheels for old glibc versions (< 2.28). Use the `old-linux` extra, which pins the last versions that still have compatible wheels:
```bash
uv add "survey-kit[old-linux]"
```


## Features

- **Calibration Weighting** - Fast entropy balancing for nonresponse bias
- **SRMI Imputation** - ML-based multiple imputation with checkpointing
- **Statistics & Standard Errors** - Proper variance estimation for complex surveys
- **Running regressions with multiply imputed data using standard python, R, or Stata tools** - statsmodels, linearmodels, pyfixest, R, and Stata behind one interface

Works with Polars, Pandas, Arrow, and DuckDB.

## Documentation

Full documentation: [https://jrothbaum.github.io/survey_kit/](https://jrothbaum.github.io/survey_kit/)

- [Calibration Guide](https://jrothbaum.github.io/survey_kit/user-guide/calibration/)
- [Imputation Guide](https://jrothbaum.github.io/survey_kit/user-guide/srmi/)
- [Statistics Guide](https://jrothbaum.github.io/survey_kit/user-guide/statistics/)
- [Guide to running regressions with multiply imputed data using standard python, R, or Stata tools](https://jrothbaum.github.io/survey_kit/user-guide/adapters/)

## Support

- [Issues](https://github.com/jrothbaum/survey_kit/issues)

## License

This project is in the public domain within the United States, and copyright and related rights in the work worldwide are waived through the CC0 1.0 Universal public domain dedication.