# Coming from `mice`

If you know R's `mice`, you already know how SRMI works. It's the same method under another name: go through
the variables one at a time, predict each from the others, and repeat. This page shows a small example in both,
and then where to find each `mice` setting.

The two aim for something slightly different. `mice` gives you a large set of methods to put together for your data.
survey_kit is built around large household surveys, and tries to make some of their tradeoffs easier:

- **A model you write out, or one that looks for patterns.** With dozens of variables, it's hard to list every curve and
  interaction that matters. The default model, LightGBM, looks for them. It's harder to read than a regression, so
  [validation](validation.md) matters more. Both packages use predictive mean matching by default for amounts.
- **Rows for people, or rows for couples.** With a row for each person, everyone is in the same model, but nothing says who
  is married to whom. With a row for each couple, spouses can predict each other, but every question becomes two variables,
  half of them are missing for people without a spouse, and the rest of the household still has to fit in somewhere.
  survey_kit keeps a row for each person, and uses the answers of the people they live with. See
  [Households and Couples](households-and-couples.md).
- **Detailed categories, or broad ones.** A detailed occupation says more than a major one, but many have only a few people.
  Each one gets its own effect, and small ones are pulled toward the average. See
  [Categories](categories.md#issue-4-a-predictor-has-hundreds-of-categories).
- **Follow-up questions that agree with the first one.** Someone who didn't work shouldn't have any hours. You say who was
  asked each question, and SRMI works out who gets a value and who can be matched to whom. See
  [Who Was Asked](who-was-asked.md).
- **Checking the models, or getting on with the analysis.** Hiding answers you know and imputing them is a good test, but it
  takes time to set up. `srmi.validate()` does it in one call. See [Validation](validation.md).

## The same example in both

The survey has 8,084 adults. Everyone was asked if they worked and if they have health insurance. Only
people who worked were asked their hours and earnings.

=== "survey_kit"
    ```python
    srmi = SRMI(
        df,
        index="id",
        predictors=["age", "sex", "education", "region"],
        n_implicates=5,
        n_iterations=10,
        seed=1234,
    )
    srmi.add("worked")
    srmi.add("hours", universe="worked")
    srmi.add("earnings", universe="worked")
    srmi.add("insured")
    srmi.run()
    ```

=== "mice"
    ```r
    --8<-- "tutorials/srmi/coming_from_mice.R"
    ```

Most of the R code handles one fact: only workers have hours and earnings. `universe="worked"` does the same
things:

| | `mice` | survey_kit |
|---|---|---|
| Someone who didn't work has 0 hours | Fill it in first | `universe=` |
| Hours don't predict `worked` | `predictorMatrix` | `universe=` |
| Workers are only matched to workers | `blots`, with `exclude = 0` | `universe=` |
| Someone imputed as not working gets 0 | `post` | `universe=` |
| `worked` comes first | `visitSequence` | Add it first |

??? note "The full example in Python"
    === "Code"
        ```python
        --8<-- "tutorials/srmi/coming_from_mice.py"
        ```

    === "Log"
        [View in separate window](../../tutorials/srmi/coming_from_mice.html){:target="_blank"}
        <iframe src="../../../tutorials/srmi/coming_from_mice.html"
            style="width: 100%; height: 800px; border: none;">
        </iframe>

## Where to find each setting

### Setting up

| `mice` | survey_kit |
|---|---|
| `m`, `maxit`, `seed` | `n_implicates=`, `n_iterations=`, `seed=` in `SRMI()` |
| `predictorMatrix`, to leave one out | `predictors=Variable.Predictors(exclude=["marital"])` in `add()` |
| `predictorMatrix`, to list them all | `model=["age", "sex"]` in `add()` |
| `formulas` | `model="~age + sex + C(region)"` in `add()` |
| `visitSequence` | The order you add the variables |
| `where`, to impute a reported value again | `missing=`, see [Who Was Asked](who-was-asked.md#allocation-flags) |
| `post` | `transforms=Variable.Transforms(post=...)`, or `universe=` for a skip pattern |
| Spouses' answers to predict each other's, by reshaping to one row per couple | `household=SRMI.Household(...)`, with one row per person, see [Households and Couples](households-and-couples.md) |
| Passive imputation, `~ I(weight / height^2)` | `transforms=Variable.Transforms(pre=...)`, see [Your Own Steps](transforms.md) |

`where` and `missing=` aren't quite the same. With `missing=`, the old value is thrown out, so the model
doesn't learn from it.

### Models

| `method` in `mice` | `modeltype=` | `parameters=` |
|---|---|---|
| `pmm` | `Variable.ModelType.Regression` | `Parameters.Regression()` |
| `norm` | `Variable.ModelType.Regression` | `Parameters.Regression(error=Parameters.ErrorDraw.Random)` |
| `logreg` | `Variable.ModelType.Regression` | `Parameters.Regression(model=Parameters.RegressionModel.Logit)` |
| `polyreg` | `Variable.ModelType.Multinomial`, or `categorical=[...]` in `SRMI()` | `Parameters.Multinomial()` |
| `polr` | `Variable.ModelType.OrderedCategorical`, or `ordered={...}` in `SRMI()` | `Parameters.OrderedCategorical(categories=[...])` |
| `rf` | `Variable.ModelType.RandomForest` | `Parameters.RandomForest()` |
| `2l.*`, for people within groups | Any of the regressions, trees or category models | `add(..., group_levels=["state"])`. Automatic for a category with many small groups |

These are the closest match, not exact copies, so you won't get identical numbers. To use regressions for
everything, as `mice` does, set `modeltype=` and `parameters=` in `SRMI()`.

### After the run

| `mice` | survey_kit |
|---|---|
| `complete(imp, "all")` | `srmi.df_implicates` |
| `imp$loggedEvents` | `srmi.warnings()` |
| `plot(imp)` | `srmi.plot_convergence()` |
| `convergence(imp)` | `srmi.convergence()` |
| `densityplot(imp)` | `srmi.plot_imputation_quality("hours")` |
| Fit a model of who's missing, and plot against it with `xyplot()` | `srmi.plot_propensity("hours")` |
| Set answers to missing, impute them, and compare | `srmi.validate()`, see [Validation](validation.md) |
| Look for relationships that the models miss | `check.differences()`, after `validate()` |
| `mice.mids(imp, maxit = 10)`, 10 more iterations | `srmi.extend(20)`, up to 20 in total |
| A loop of `mice.mids()` and `convergence()`, to stop once it has settled | `n_iterations=SRMI.Convergence(...)`, see [Running and Checking](running-and-reviewing.md#issue-4-has-it-settled) |
| `with()` and `pool()` | `mi_ses_from_function()`, or a [regression adapter](../adapters.md) such as `mi_ses_from_statsmodels()` |
| `futuremice()` | Runs in parallel by default. See [limits](running-and-reviewing.md#issue-2-it-uses-too-much-of-the-computer) |

## What's only in one of them

**survey_kit** also has:

- [Joint accounts](households-and-couples.md#issue-3-joint-accounts), and one answer for a whole household
- Answers that are often [the same as another one](categories.md#issue-5-the-variable-is-often-the-same-as-another-one-ie-occupation-last-year-and-last-week),
  such as occupation this year and last year
- Categories imputed [in steps](categories.md#issue-6-you-want-to-decide-whats-imputed-first)
- Matching on [several versions of a variable](lightgbm.md#issue-2-one-prediction-isnt-enough-to-find-a-similar-person),
  such as earnings and log earnings, and [quantile models](lightgbm.md#issue-1-the-same-average-but-a-different-range)
- [Tuning](lightgbm.md#issue-6-finding-better-settings) with `tune=True`
- Hot decks
- Runs that save their progress and can be [picked up again](running-and-reviewing.md)

**`mice`** has many more methods, including ones other people have written for it, and can impute several variables
at once from one joint model. It's also much more widely used and cited, and
[van Buuren's book](https://stefvanbuuren.name/fimd) explains it thoroughly.

For the thinking behind survey_kit's defaults, see [Design Decisions](design.md).
