# Imputation/SRMI

## What Is It

Suppose you have some variable ($y$) that has missing observations (some people didn't respond to the survey or data was left blank in the administrative record, etc.).  You also have some set of characteristics that are observable, with no missing information ($X$).  The basic idea of imputation is to estimate the distribution of $y$ conditional on $X$, or $f(y|X)$ and then use that estimate to draw plausible values of $y$ for each missing observation so that you can get an estimate of some statistic of $Q(y)$ (the mean, the median, a regression coefficient that conditions on $y$, ...).  The imputation model must be "congenial" to estimate a given statistic (or "proper"), which means the imputes should be drawn such that $Q(\hat{y})$ is unbiased and the estimates have valid confidence intervals (i.e. uncertainty is accounted for correctly - see [van Buuren, 2018](https://stefvanbuuren.name/fimd) for a much more accurate and thorough discussion).   

When actually doing the imputation you have several choices:

1. **How will you estimate $f(y|X)$?** - What functional form will you use and how will you estimate the parameters?  A regression, a hot deck, machine learning?  Embedded in this is what do you include in $X$.
1. **How will you draw values of $y$ given your estimate of $f(y|X)$?** - draw from the error distribution from your regression ($\hat{e}$), use the empirical distribution of observed values with the same/similar expected values ($\hat{y}$) as in predicted mean matching or a hot deck, etc.
1. **How will you account for the relationship between imputed variables in your model?** Suppose you have several variables with missing values, such that you want to estimate $f(y_1|X, y_2)$ and $f(y_2|X,y_1)$, how will you account for the relationship between $y_1$ and $y_2$?  This is what [Sequential Regression Multivariate Imputation (SRMI)](https://www150.statcan.gc.ca/n1/en/pub/12-001-x/2001001/article/5857-eng.pdf?st=TzHpqnV2) is for.  You iteratively run the estimation, where in the first iteration $^{(1)}$, you estimate $f(y_1^{(1)}|X)$ (ignoring the relationship between $y_1$ and $y_2$), then impute $f(y_2^{(1)}|X,y_1^{(1)})$ (not ignoring the relationship between $y_2$ and $y_1$).  Then, in the second iteration $^{(2)}$, you estimate $f(y_1^{(2)}|X,y_2^{(1)})$, with the imputed $y_2$ from the prior iteration to incorporate the relationship between the two $y$ variables.  You then re-impute $y_2^{(2)}$ with the newly imputed values for $y_1^{(2)}$.  You continue with additional iterations (up to $k$, for example) until you have converged to the covariate distributions of $f(y_1^{(k)}|X,y_2^{(k-1)})$=$f(y_1|X,y_2)$ and $f(y_2^{(k)}|X,y_1^{(k)})$=$f(y_2|X,y_1)$.  Many imputations (such as most done at the U.S. Census Bureau) do not do this and stop after the first iteration, where $f(y_1^{(1)}|X)$ was estimated without conditioning on $y_2$ (or other variables with missing information). 
1. **How do you account for uncertainty?**  You should use multiple imputation ([Rubin, 1987](https://onlinelibrary.wiley.com/doi/book/10.1002/9780470316696)), which means that you take some number of independent draws of $y$ for each missing observation.  This allows you to account for uncertainty in $f(y|X)$.  However, most estimation methods involve estimating $f(y|X,\theta)$, where $\theta$ could be the regression coefficients from an OLS regression.  Since you are estimating $\hat{\theta}$, the estimates have uncertainty as well, which should be incorporated into the imputation.  This package handles this through taking a [Bayes Bootstrap](https://pmc.ncbi.nlm.nih.gov/articles/PMC3703677/) of the sample at each step of the estimation.

The tutorials below show how you can make some of these choices.  For example, by choosing the imputation model type and the method for drawing imputed values, you are choosing $f$.  By specifying the imputation formula (either as an R-style formula or a list of variables names), you are specifying $X$.  By setting the number of iterations (n_iterations), you are choosing to/not to do SRMI.  By setting the number of implicates (n_implicates), you choose whether to do single/multiple imputation.

## Why Use It

This package was built to handle production-scale multiple imputation for complex survey data. It provides capabilities that go beyond typical imputation packages:

* **Speed and Scale** - Built on [polars](https://pola.rs) to handle large datasets efficiently. Impute datasets with hundreds of thousands or millions of observations on a standard laptop in minutes rather than hours.  You can pass data in any form supported by [Narwhals](https://narwhals-dev.github.io/narwhals/) and you'll get your data back in that form (Pandas, Polars, DuckDB, PyArrow, etc.).  We just use polars under the hood for speed.

* **Production-Grade Reliability** - Designed for long-running imputation pipelines with managed state and checkpointing. If your imputation is interrupted (power outage, server maintenance, hitting time limits,  you want to use your laptop to play a game), you can resume exactly where you left off without losing work.

* **Flexible Method Mixing** - Different variables need different approaches. Impute demographic variables via hot deck, income with gradient boosting, and binary indicators with PMM—all in one coherent framework with proper iteration.

* **Survey structure built in** - Real survey data has intricate relationships, and the package handles them directly:

    * **Follow-up questions** - impute "worked?", then self-employment only for workers, then their earnings, all consistent with each other ([Parents and Universes](universes.md))
    * **Households and couples** - use the spouse's and other members' values as predictors, draw spouses one at a time, keep joint accounts shared, and impute household items once per household ([Households and Couples](households.md))
    * **Point masses at zero** - two-part models for amounts most people don't have ([Semicontinuous Variables](semicontinuous-variables.md))

    No reshaping, and no separate runs that would break SRMI's iteration.

* **Arbitrary Pre/Post Processing** - Run your own expressions or functions before or after any variable's imputation: recompute derived variables, apply edits, update household totals ([Transforms and Predictors](transforms.md)).

* **Modern Methods** - Gradient boosting ([LightGBM](https://lightgbm.readthedocs.io/en/stable/)) with quantile models, cross-fitted predicted mean matching and hyperparameter tuning ([LightGBM](lightgbm.md)), plus convergence checks that can stop the run or extend it ([Convergence](diagnostics-convergence.md)).

Other tools can be integrated into this package, but the default is LightGBM for its speed and accuracy (some other tools include [XGBoost](https://xgboost.readthedocs.io/en/stable/python/python_intro.html), [Catboost](https://catboost.ai/docs/en/), [random forest](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html)).

### Tested at Scale

This package integrates knowledge gained from years of research at the U.S. Census Bureau:

- [Income imputation in the Current Population Survey's Annual Social and Economic Supplement](https://academic.oup.com/jssam/article-abstract/10/1/81/5943180)
- [Analysis of administrative data from the Supplemental Nutrition Assistance Program](https://www.aeaweb.org/articles?id=10.1257/pandp.20221040)  
- [Development of the National Experimental Well-being Statistics Project](https://www.census.gov/data/experimental-data-products/national-experimental-wellbeing-statistics.html)

It was designed to handle imputing hundreds of variables across multiple iterations (SRMI) with samples ranging from hundreds of thousands to hundreds of millions of records, with complex dependency structures between variables.

### When to Use This vs. Other Packages

**Use this package when you:**

- Work with large datasets (>100K rows) where performance matters
- Need production reliability with checkpoint/resume capability
- Want to mix different imputation methods intelligently
- Have complex variable dependencies that require custom logic
- Need modern ML approaches (gradient boosting, quantile regression)
- Require hot deck or statistical matching methods

**Use mice or similar packages when you:**

- Work with smaller datasets (<100K rows)
- Just want something that works and you can cite
- Want a simpler API with simpler defaults


**Note:** This package assumes familiarity with imputation methodology. It provides powerful, flexible tools for implementing complex imputation strategies correctly at scale. If you need a point-and-click solution with extensive guardrails, traditional packages may be more appropriate.

## API

See the full [Imputation/SRMI API documentation](../../api/srmi.md)

## A Simple Example

The fastest way to get started is `SRMI.simple_model()` - point it at a dataframe and an id
column, and it figures out which columns need imputing, whether each one is binary or
continuous, and picks a sensible model for each one. No `Variable` objects to build by hand.

```python
from survey_kit.imputation.srmi import SRMI

srmi = SRMI.simple_model(
    df=df,
    index="person_id",
    replication=SRMI.Replication(n_implicates=5, n_iterations=5),
)
srmi.run()

df_imputed = srmi.df_implicates
```

Survey data usually needs more control, and building the variables yourself gives it. Here
earnings exist only for people who worked, couples are drawn one spouse at a time, and SNAP is
imputed once per household. `df` has one row per person, with a household id (`h_seq`), a line
number within the household (`line`) and the spouse's line number (`spouse`, 0 for none):

```python
import narwhals as nw
from survey_kit.imputation.parameters import Parameters
from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.variable import Variable

#   The columns that predict each variable - these have no missing values
demographics = ["age", "sex", "education"]

#   Adds columns built from other people's values: couple_oth_earnings (the
#       spouse's), hh_tot_earnings (the household's) and hh_n_oth (how many
#       other people are in the household)
groups = {
    "hh": SRMI.Group(index="h_seq", sources=["earnings"], representative=nw.col("line") == 1, total=True),
    "couple": SRMI.Group.pairs(unit="h_seq", line="line", pointer="spouse", sources=["earnings"]),
}
variables = [
    Variable(impute_var="worked", model=demographics, modeltype=Variable.ModelType.Regression,
             parameters=Parameters.Regression(model=Parameters.RegressionModel.Logit)),
    Variable(impute_var="earnings", model=demographics + ["couple_oth_earnings"], parent="worked",
             modeltype=Variable.ModelType.LightGBM, parameters=Parameters.LightGBM()),
    Variable(impute_var="snap", model=["hh_tot_earnings", "hh_n_oth"], unit="hh",
             modeltype=Variable.ModelType.Regression,
             parameters=Parameters.Regression(model=Parameters.RegressionModel.Logit)),
]
srmi = SRMI(df=df, variables=variables, index=["h_seq", "line"], groups=groups,
            defaults=SRMI.Defaults(weight="weight"),
            replication=SRMI.Replication(n_implicates=5, n_iterations="auto"))
srmi.run()
```

`model=` is the list of columns that predict the variable (or an R-style formula). The group
columns are kept up to date as people's earnings are imputed.

The pages below take each piece in turn.

## Learn More

**Quick start with `simple_model()`**

- [Getting Started](getting-started.md) - from raw data to completed imputations
- [Variable Types & Models](variable-types-and-models.md) - categorical variables, and which
  model imputes which variable
- [Categorical Predictors & Group Effects](categorical-and-group-effects.md) - categorical
  predictors, and borrowing strength across groups (like states)
- [Semicontinuous Variables](semicontinuous-variables.md) - a y/n plus an amount
- [Controlling Predictors](controlling-predictors.md) - keeping columns out of models

**Building an imputation yourself** - these tutorials share one synthetic CPS ASEC-like file
(`survey_kit.tutorials.data.synthetic_survey()`), and each adds one piece

- [Variables and Models](variables-and-models.md) - one `Variable` per column, any model
- [Parents and Universes](universes.md) - follow-up questions that depend on earlier answers
- [Households and Couples](households.md) - other members' values, spouses, joint accounts,
  household items
- [Transforms and Predictors](transforms.md) - your own steps before and after imputations
- [LightGBM](lightgbm.md) - quantile models, cross-fitting and tuning

**Running and checking**

- [Running: Weights, Parallel, Saving](running-and-reviewing.md) - weights, machine budgets,
  resuming and extending runs, warnings
- [Convergence](diagnostics-convergence.md) - did the iterations settle?
- [Imputation Quality & Propensity](diagnostics-quality-propensity.md) - do the imputed values
  look plausible?

**[Putting It All Together](putting-it-together.md)** - all of it on a synthetic CPS
ASEC-like file, through to estimates with standard errors: how the pieces combine, and an
"I want to..." table
