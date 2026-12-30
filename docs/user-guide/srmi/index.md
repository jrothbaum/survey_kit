# Imputation/SRMI

## What Is It

Suppose you have some variable ($y$) that has missing observations (some people didn't respond to the survey or data was left blank in the administrative record, etc.).  You also have some set of characteristics that are observable, with no missing information ($X$).  The basic idea of imputation is to estimate the distribution of $y$ conditional on $X$, or $f(y|X)$ and then use that estimate to draw plausible values of $y$ for each missing observation so that you can get an estimate of some statistic of $Q(y)$ (the mean, the median, a regression coefficient that conditions on $y$, ...).  The imputation model must be "congenial" to estimate a given statistic (or "proper"), which means the imputes should be drawn such that $Q(\hat{y})$ is unbiased and the estimates have valid confidence intervals (i.e. uncertainty is accounted for correctly - see [van Buuren, 2018](https://stefvanbuuren.name/fimd) for a much more accurate and thorough discussion).   

When actually doing the imputation you have several choices:

1. **How will you estimate $f(y|X)$?** - What functional form will you use and how will you estimate the parameters?  A regression, a hot deck, machine learning?  Embedded in this is what do you include in $X$.
1. **How will you draw values of $y$ given your estimate of $f(y|X)$?** - draw from the error distribution from your regression ($\hat{e}$), use the empirical distribution of observed values with the same/similar expected values ($\hat{y}$) as in predicted mean matching or a hot deck, etc.
1. **How will you account for the relationship between imputed variables in your model?** Suppose you have several variables with missing values, such that you want to estimate $f(y_1|X, y_2)$ and $f(y_2|X,y_1)$, how will you account for the relationship between $y_1$ and $y_2$?  This is what [Sequential Regression Multivariate Imputation (SRMI)](https://www150.statcan.gc.ca/n1/en/pub/12-001-x/2001001/article/5857-eng.pdf?st=TzHpqnV2) is for.  You iteratively run the estimation, where in the first iteration $^{(1)}$, you estimate $f(y_1^{(1)}|X)$ (ignoring the relationship between $y_1$ and $y_2$), then impute $f(y_2^{(1)}|X,y_1^{(1)})$ (not ignoring the relationship between $y_2$ and $y_1$).  Then, in the second iteration $^{(2)}$, you estimate $f(y_1^{(2)}|X,y_2^{(1)})$, with the imputed $y_2$ from the prior iteration to incorporate the relationship between the two $y$ variables.  You then re-impute $y_2^{(2)}$ with the newly imputed values for $y_1^{(2)}$.  You continue with additional iterations (up to $k$, for example) until you have converged to the covariate distributions of $f(y_1^{(k)}|X,y_2^{(k-1)})$=$f(y_1|X,y_2)$ and $f(y_2^{(k)}|X,y_1^{(k)})$=$f(y_2|X,y_1)$.  Many imputations (such as most done at the U.S. Census Bureau) do not do this and stop after the first iteration, where $f(y_1^{(1)}|X)$ was estimated without conditioning on $y_2$ (or other variables with missing information). 
1. **How do you account for uncertainty?**  You should use multiple imputation ([Rubin, 1987](https://onlinelibrary.wiley.com/doi/book/10.1002/9780470316696)), which means that you take some number of independent draws of $y$ for each missing observation.  This allows you to account for uncertainty in $f(y|X)$.  However, most estimation methods involve estimating $f(y|X,\theta)$, where $\theta$ could be the regression coefficients from an OLS regression.  Since you are estimating $\hat{\theta}$, the estimates have uncertainty as well, which should be incorporated into the imputation.  This package handles this through taking a [Bayes Bootstrap](https://pmc.ncbi.nlm.nih.gov/articles/PMC3703677/) of the sample at each step of the estimation.

The tutorials below show how you can make some of these choices.  For example, by choosing the imputation model type and the method for drawing imputed values, you are choosing $f$.  By specifying the imputation formula (either as an R-style formula or a list of variables names), you are specifying $X$.  By setting the number of iterations (n_iterations), you are choosing to/not to do SRMI.  By setting the number of implicates (n_implicates), you choose whether to do single/multiple imputation.

No imputation gets every statistic right. Only the true values would. The aim is estimates and confidence intervals you can trust for the questions you'll ask. A relationship that isn't included in the model, or that the model only partly captures, will usually be too weak in the imputed data. Include the variables you plan to analyze, and check the relationships you care about most.

## Why Use It

This package was built to handle production-scale multiple imputation for complex survey data. It provides capabilities that go beyond typical imputation packages:

* **Speed and Scale** - Built on [polars](https://pola.rs) to handle large datasets efficiently. How long a run takes depends mostly on how many people and variables you have. On a computer with 16 CPUs, 5 completed files of a few variables for 500,000 people took about a minute, and all of the income, work and insurance variables in the CPS ASEC (more than 80) take several hours.  You can pass data in any form supported by [Narwhals](https://narwhals-dev.github.io/narwhals/) and you'll get your data back in that form (Pandas, Polars, DuckDB, PyArrow, etc.).  We just use polars under the hood for speed.

* **Production-Grade Reliability** - Designed for long-running imputation pipelines with managed state and checkpointing. If your imputation is interrupted (power outage, server maintenance, hitting time limits,  you want to use your laptop to play a game), you can resume exactly where you left off without losing work.

* **Flexible Method Mixing** - Different variables need different approaches. Impute demographic variables via hot deck, income with gradient boosting, and binary indicators with PMM—all in one coherent framework with proper iteration.

* **Survey structure built in** - Real survey data has intricate relationships, and the package handles them directly:

    * **Follow-up questions** - impute "worked?", then self-employment only for workers, then their earnings, all consistent with each other ([Who Was Asked](who-was-asked.md))
    * **Households and couples** - the answers of the spouse and the rest of the household help to predict each person's. You choose which ones. Draw spouses one at a time, keep joint accounts shared, and impute household items once per household ([Households and Couples](households-and-couples.md))
    * **Detailed categories** - occupations, industries or counties with only a few people each get their own effects, and small ones are pulled toward the average ([Categories](categories.md))
    * **Point masses at zero** - two-part models for amounts most people don't have ([Setting Up an Imputation Model](first-imputation.md))

    No reshaping, and no separate runs that would break SRMI's iteration.

* **Validation in One Call** - `srmi.validate()` hides answers that people gave, imputes them with your models, and lists what's clearly off: bias, coverage, and relationships that are too weak. `differences()` then looks for what the models are missing ([Validation](validation.md)).

* **Arbitrary Pre/Post Processing** - Run your own expressions or functions before or after any variable's imputation: recompute derived variables, apply edits, update household totals ([Your Own Steps](transforms.md)).

* **Modern Methods** - Gradient boosting ([LightGBM](https://lightgbm.readthedocs.io/en/stable/)) with quantile models, cross-fitted predicted mean matching and hyperparameter tuning ([LightGBM Settings](lightgbm.md)), plus convergence checks that can stop the run or extend it ([Running and Checking](running-and-reviewing.md)).

Other tools can be integrated into this package, but the default is LightGBM for its speed and accuracy (some other tools include [XGBoost](https://xgboost.readthedocs.io/en/stable/python/python_intro.html), [Catboost](https://catboost.ai/docs/en/), [random forest](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html)).

### Tested at Scale

This package integrates knowledge gained from years of research at the U.S. Census Bureau:

- [Income imputation in the Current Population Survey's Annual Social and Economic Supplement](https://academic.oup.com/jssam/article-abstract/10/1/81/5943180)
- [Analysis of administrative data from the Supplemental Nutrition Assistance Program](https://www.aeaweb.org/articles?id=10.1257/pandp.20221040)  
- [Development of the National Experimental Well-being Statistics Project](https://www.census.gov/data/experimental-data-products/national-experimental-wellbeing-statistics.html)

It was designed to handle imputing hundreds of variables across multiple iterations (SRMI) with samples ranging from hundreds of thousands to hundreds of millions of records, with complex dependency structures between variables.

## API

See the full [Imputation/SRMI API documentation](../../api/srmi.md)

## A Simple Example

`srmi.add()` sets up the imputation one variable at a time. Here `df` has one row per person,
with a household id (`h_seq`), a line number within the household (`line`) and the
spouse's line number (`spouse`, 0 for none):

```python
import polars as pl
from survey_kit.imputation.srmi import SRMI

srmi = SRMI(
    df,
    index=["h_seq", "line"],
    weight="weight",
    predictors=["age", "sex", "education"],
    household=SRMI.Household(
        unit="h_seq",
        line="line",
        partner="spouse",
        head=pl.col("line") == 1,
        partner_in_every_model=["earnings"],
        household_in_every_model=["earnings"],
    ),
    n_implicates=5,
    n_iterations=10,
)
srmi.add_two_part("earnings", yn_var="worked")   # receipt, then amount
srmi.add("hours", universe="worked")             # in universe if worked
srmi.add("snap", unit="hh")                      # one value per household
srmi.run()

df_imputed = srmi.df_implicates
```

Each variable is predicted from `predictors`, all of the other variables, and the
earnings of the spouse and the rest of the household, by LightGBM with predictive mean matching. Start with
**[Setting Up an Imputation Model](first-imputation.md)**, the first of eight short tutorials that build
up to a whole survey.

If your data has no such structure, `SRMI.simple_model()` is shorter still: it finds the
columns with missing values and picks a model for each.

```python
srmi = SRMI.simple_model(df=df, index="person_id")
srmi.run()
```

For full control, build each model yourself as a `Variable`. That's what `add()` does for you,
and the two can be mixed: `srmi.variables` is the list of them.

## Learn More

Each page takes the issues you run into in a survey one at a time, and shows the code that handles each one.
All but the last use the same made-up income survey, which comes with the package
(`survey_kit.tutorials.data.synthetic_survey()`), so you can run them as they are.

**Step-by-step walkthrough**:

1. [Setting Up an Imputation Model](first-imputation.md): the main issues in imputing a survey, and the code
   for each
2. [Who Was Asked](who-was-asked.md): questions only some people were asked, and files that have already been
   imputed
3. [Categories](categories.md): education and occupation, with and without an order
4. [Households and Couples](households-and-couples.md): spouses, joint accounts, and one answer for the whole
   household
5. [Choosing Models](choosing-models.md): amounts that vary a lot, regressions and hot decks
6. [Running and Checking](running-and-reviewing.md): saving a long run, and whether to trust the results
7. [A Whole Survey](impute-a-survey.md): from start to finish, with standard errors
8. [Validation](validation.md): hide answers you know, impute them, and see what the models get wrong
9. [A Real Survey: the CPS](cps-asec.md): the same steps on the CPS ASEC

**In a hurry?** [`simple_model()`](getting-started.md) imputes every column with missing values, if your file has
no skip patterns or households.

**When you need more control:**

- [Your Own Steps](transforms.md): edit rules, and predictors calculated from imputed values
- [LightGBM Settings](lightgbm.md): how values are matched, and tuning
- [Building Variables by Hand](variables-and-models.md): what `add()` does for you, and every type of model

**Why it works the way it does:** [Design Decisions](design.md) covers the main choices we made, and how they might help you

**If you use R's `mice`:** [Coming from mice](coming-from-mice.md) has the same imputation in both, and where to find each
`mice` setting
