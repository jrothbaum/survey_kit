# Which Settings Work Together

For people working on survey_kit. `model_options.py` writes this page, so run it again instead of editing it:

```
.venv/bin/python benchmarks/imputation/model_options.py
```

It imputes a file of 1,500 people, with 30% of one variable missing, once for each combination. That shows what runs, not how accurate it is. Each setting is compared to the same run without it, from the same seed. The script fails if there's a bug.

|  |  |
| --- | --- |
| ✅ | Runs, and the answers are possible ones that are related to the truth |
| 🔧 | Could make sense, but isn't built. An error before the run starts |
| ❌ | Doesn't make sense, so it's an error before the run starts |
| ⚪ | Runs, but the setting doesn't change anything |
| – | The model doesn't have this setting |
| 🕐 | **Bug:** an error with an explanation, but only once the run gets to that variable |
| ⚠️ | **Bug:** runs, but the answers are wrong |
| 💥 | **Bug:** an error that doesn't say what to change |

The reasons are in [the last section](#why).

## Model, `error=` and kind of variable

| Model | `error=` | Amount | y/n | Ordered category | Text category |
| --- | --- | --- | --- | --- | --- |
| Regression, OLS | pmm | ✅ | ✅ | ✅ | ❌ |
| Regression, OLS | Random | ✅ | ✅ | ❌ | ❌ |
| Regression, OLS | leaf | ❌ | ❌ | ❌ | ❌ |
| Regression, Logit | pmm | ❌ | ✅ | ❌ | ❌ |
| Regression, Logit | Random | ❌ | ✅ | ❌ | ❌ |
| Regression, Logit | leaf | ❌ | ❌ | ❌ | ❌ |
| LightGBM | pmm | ✅ | ✅ | ✅ | ❌ |
| LightGBM | Random | ✅ | ✅ | ❌ | ❌ |
| LightGBM | leaf | ❌ | ❌ | ❌ | ❌ |
| LightGBM, binary | pmm | ❌ | ✅ | ❌ | ❌ |
| LightGBM, binary | Random | ❌ | ✅ | ❌ | ❌ |
| LightGBM, binary | leaf | ❌ | ❌ | ❌ | ❌ |
| LightGBM, quantiles | pmm | ✅ | ❌ | ✅ | ❌ |
| LightGBM, quantiles | Random | ✅ | ❌ | ❌ | ❌ |
| LightGBM, quantiles | leaf | ❌ | ❌ | ❌ | ❌ |
| RandomForest | pmm | ✅ | ✅ | ✅ | ❌ |
| RandomForest | Random | ✅ | ✅ | ❌ | ❌ |
| RandomForest | leaf | ✅ | ✅ | ✅ | ❌ |
| XGBoost | pmm | ✅ | ✅ | ✅ | ❌ |
| XGBoost | Random | ✅ | ✅ | ❌ | ❌ |
| XGBoost | leaf | ✅ | ✅ | ✅ | ❌ |
| CatBoost | pmm | ✅ | ✅ | ✅ | ❌ |
| CatBoost | Random | ✅ | ✅ | ❌ | ❌ |
| CatBoost | leaf | ✅ | ✅ | ✅ | ❌ |
| SklearnModel, trees | pmm | ✅ | ✅ | ✅ | ❌ |
| SklearnModel, trees | Random | ✅ | ✅ | ❌ | ❌ |
| SklearnModel, trees | leaf | ✅ | ✅ | ✅ | ❌ |
| SklearnModel, ridge | pmm | ✅ | ✅ | ✅ | ❌ |
| SklearnModel, ridge | Random | ✅ | ✅ | ❌ | ❌ |
| SklearnModel, ridge | leaf | ❌ | ❌ | ❌ | ❌ |
| Multinomial | – | ❌ | ✅ | ✅ | ✅ |
| OrderedCategorical | none (hot deck) | ✅ | ✅ | ✅ | ✅ |
| OrderedCategorical | pmm | ✅ | ✅ | ✅ | ✅ |
| OrderedCategorical | Random | ❌ | ❌ | ❌ | ❌ |
| OrderedCategorical | leaf | ✅ | ✅ | ✅ | ✅ |
| HotDeck | – | ✅ | ✅ | ✅ | ✅ |
| StatMatch | – | ✅ | ✅ | ✅ | ✅ |
| TwoSampleRegression | – | ✅ | ✅ | ❌ | ❌ |
| Your own (SRMI.Imputer) | pmm | ✅ | ✅ | ✅ | ❌ |
| Your own (SRMI.Imputer) | Random | ✅ | ❌ | ❌ | ❌ |
| Your own (SRMI.Imputer) | leaf | ❌ | ❌ | ❌ | ❌ |

## The same, with `group_levels=`

One list (`["state", "county"]`) and separate lists (`[["state", "county"], ["job"]]`). Blank means it doesn't work without groups either.

| Model | `error=` | Amount | y/n | Ordered category | Text category |
| --- | --- | --- | --- | --- | --- |
| Regression, OLS | pmm | ✅ | ✅ | ✅ |  |
| Regression, OLS | Random | ✅ | ✅ |  |  |
| Regression, OLS | leaf |  |  |  |  |
| Regression, Logit | pmm |  | ✅ |  |  |
| Regression, Logit | Random |  | ✅ |  |  |
| Regression, Logit | leaf |  |  |  |  |
| LightGBM | pmm | ✅ | ✅ | ✅ |  |
| LightGBM | Random | ✅ | ✅ |  |  |
| LightGBM | leaf |  |  |  |  |
| LightGBM, binary | pmm |  | ✅ |  |  |
| LightGBM, binary | Random |  | ✅ |  |  |
| LightGBM, binary | leaf |  |  |  |  |
| LightGBM, quantiles | pmm | ✅ |  | ✅ |  |
| LightGBM, quantiles | Random | ✅ |  |  |  |
| LightGBM, quantiles | leaf |  |  |  |  |
| RandomForest | pmm | ✅ | ✅ | ✅ |  |
| RandomForest | Random | ✅ | ✅ |  |  |
| RandomForest | leaf | ✅ | ✅ | ✅ |  |
| XGBoost | pmm | ✅ | ✅ | ✅ |  |
| XGBoost | Random | ✅ | ✅ |  |  |
| XGBoost | leaf | ✅ | ✅ | ✅ |  |
| CatBoost | pmm | ✅ | ✅ | ✅ |  |
| CatBoost | Random | ✅ | ✅ |  |  |
| CatBoost | leaf | ✅ | ✅ | ✅ |  |
| SklearnModel, trees | pmm | ✅ | ✅ | ✅ |  |
| SklearnModel, trees | Random | ✅ | ✅ |  |  |
| SklearnModel, trees | leaf | ✅ | ✅ | ✅ |  |
| SklearnModel, ridge | pmm | ✅ | ✅ | ✅ |  |
| SklearnModel, ridge | Random | ✅ | ✅ |  |  |
| SklearnModel, ridge | leaf |  |  |  |  |
| Multinomial | – |  | ✅ | ✅ | ✅ |
| OrderedCategorical | none (hot deck) | ✅ | ✅ | ✅ | ✅ |
| OrderedCategorical | pmm | 🔧 | 🔧 | 🔧 | 🔧 |
| OrderedCategorical | Random |  |  |  |  |
| OrderedCategorical | leaf | 🔧 | 🔧 | 🔧 | 🔧 |
| HotDeck | – | – | – | – | – |
| StatMatch | – | – | – | – | – |
| TwoSampleRegression | – | – | – |  |  |
| Your own (SRMI.Imputer) | pmm | – | – | – |  |
| Your own (SRMI.Imputer) | Random | – |  |  |  |
| Your own (SRMI.Imputer) | leaf |  |  |  |  |

## Other settings

One at a time, for the kind of variable each model is meant for, with every `error=` that works, and with and without `group_levels=`. A cell has the usual result first, then the exceptions.

### Regressions and LightGBM

|  | Regression, OLS | Regression, Logit | LightGBM | LightGBM, binary | LightGBM, quantiles |
| --- | --- | --- | --- | --- | --- |
| **`knearest=`**<br>Fewer donors to choose from | ✅<br>Random – | ✅<br>Random – | –<br>pmm ✅ | ✅<br>Random – | ✅<br>Random – |
| **`winsor=`**<br>Limits on extreme values | ✅<br>Random – | ⚪<br>Random – | –<br>pmm ✅ | ⚪<br>Random – | ✅<br>Random – |
| **`donate_by=`**<br>Donors from the same group | ✅<br>Random – | ✅<br>Random – | –<br>pmm ✅ | ✅<br>Random – | ✅<br>Random – |
| **`donate_list=`**<br>Another variable from the same donor | ✅<br>Random – | ✅<br>Random – | –<br>pmm ✅ | ✅<br>Random – | ✅<br>Random – |
| **`match_on=`**<br>Matching on more than one form of the variable | ✅<br>Random – | ⚪<br>Random – | –<br>pmm ✅ | ⚪<br>Random – | ❌<br>Random – |
| **`cv_folds=`**<br>Donors predicted by models fit to others | – | – | ✅ | ✅ | ✅<br>Random without groups ⚪ |
| **`random_share=`**<br>Fit to a part of the donors | ✅ | ✅ | – | – | – |
| **`group_shrinkage_k=`**<br>Fixed shrinkage, with groups | ✅ | ✅ | ✅ | ✅ | ✅ |
| **`categorical_feature=`**<br>A predictor as a category | – | – | – | – | – |
| **`steps=`**<br>A category in steps | – | – | – | – | – |
| **`tune=`**<br>Tuning, with a folder in Tuner(path_save_dir=) | – | – | ✅ | ✅ | ✅ |
| **tune=, no folder**<br>Tuning, without one | – | – | ✅ | ✅ | ✅ |
| **`weight=`**<br>A survey weight | ✅ | ✅ | ✅ | ✅ | ✅ |
| **bootstrap off**<br>No bootstrap | ✅ | ✅ | ✅ | ✅ | ✅ |
| **missing predictor**<br>A predictor with missing values | ❌ | ❌ | ✅ | ✅ | ✅ |
| **text predictor**<br>A text predictor, in categorical= | ✅ | ✅ | ✅ | ✅ | ✅ |
| **text, not declared**<br>A text predictor, without categorical= | ✅ | ✅ | ✅ | ✅ | ✅ |
| **`By=`**<br>A model for each group | ✅ | ✅ | ✅ | ✅ | ✅ |
| **`universe=`**<br>Only some people are asked | ✅ | ✅ | ✅ | ✅ | ✅ |
| **`same_as=`**<br>Often the same as another answer | ✅ | ✅ | ✅ | ✅ | ✅ |
| **`groups=`**<br>The other one in a couple as a predictor. Couples are drawn one at a time, if the model can | ✅ | ✅ | ✅ | ✅ | ✅ |
| **two_part**<br>add_two_part() | ✅ | – | ✅ | – | ✅ |

### Trees and scikit-learn

|  | RandomForest | XGBoost | CatBoost | SklearnModel, trees | SklearnModel, ridge |
| --- | --- | --- | --- | --- | --- |
| **`knearest=`**<br>Fewer donors to choose from | ✅<br>Random –<br>leaf ⚪ | ✅<br>Random –<br>leaf ⚪ | ✅<br>Random –<br>leaf ⚪ | ✅<br>Random –<br>leaf ⚪ | –<br>pmm ✅ |
| **`winsor=`**<br>Limits on extreme values | ✅<br>Random – | ✅<br>Random – | ✅<br>Random – | ✅<br>Random – | –<br>pmm ✅ |
| **`donate_by=`**<br>Donors from the same group | ✅<br>Random – | ✅<br>Random – | ✅<br>Random – | ✅<br>Random – | –<br>pmm ✅ |
| **`donate_list=`**<br>Another variable from the same donor | ✅<br>Random – | ✅<br>Random – | ✅<br>Random – | ✅<br>Random – | –<br>pmm ✅ |
| **`match_on=`**<br>Matching on more than one form of the variable | ✅<br>Random –<br>leaf ❌ | ✅<br>Random –<br>leaf ❌ | ✅<br>Random –<br>leaf ❌ | ✅<br>Random –<br>leaf ❌ | –<br>pmm ✅ |
| **`cv_folds=`**<br>Donors predicted by models fit to others | ✅ | ✅<br>leaf ⚪ | ✅<br>leaf ⚪ | ✅<br>leaf without groups ⚪ | ✅ |
| **`random_share=`**<br>Fit to a part of the donors | ✅ | ✅ | ✅ | ✅ | ✅ |
| **`group_shrinkage_k=`**<br>Fixed shrinkage, with groups | ✅ | ✅ | ✅ | ✅ | ✅ |
| **`categorical_feature=`**<br>A predictor as a category | – | ✅ | ✅ | ❌ | ❌ |
| **`steps=`**<br>A category in steps | – | – | – | – | – |
| **`tune=`**<br>Tuning, with a folder in Tuner(path_save_dir=) | ✅ | ✅ | ✅ | ✅ | ✅ |
| **tune=, no folder**<br>Tuning, without one | ✅ | ✅ | ✅ | ✅ | ✅ |
| **`weight=`**<br>A survey weight | ✅ | ✅ | ✅ | ✅ | ✅ |
| **bootstrap off**<br>No bootstrap | ✅ | ✅ | ✅ | ✅ | ✅ |
| **missing predictor**<br>A predictor with missing values | ✅ | ✅ | ✅ | ✅ | ❌ |
| **text predictor**<br>A text predictor, in categorical= | ✅ | ✅ | ✅ | ✅ | ✅ |
| **text, not declared**<br>A text predictor, without categorical= | ✅ | ✅ | ✅ | ✅ | ✅ |
| **`By=`**<br>A model for each group | ✅ | ✅ | ✅ | ✅ | ✅ |
| **`universe=`**<br>Only some people are asked | ✅ | ✅ | ✅ | ✅ | ✅ |
| **`same_as=`**<br>Often the same as another answer | ✅ | ✅ | ✅ | ✅ | ✅ |
| **`groups=`**<br>The other one in a couple as a predictor. Couples are drawn one at a time, if the model can | ✅ | ✅ | ✅ | ✅ | ✅ |
| **two_part**<br>add_two_part() | ✅ | ✅ | ✅ | ✅ | ✅ |

### Categories, hot decks and others

|  | Multinomial | OrderedCategorical | HotDeck | StatMatch | TwoSampleRegression | Your own (SRMI.Imputer) |
| --- | --- | --- | --- | --- | --- | --- |
| **`knearest=`**<br>Fewer donors to choose from | – | ✅<br>with groups 🔧<br>leaf ⚪ | – | – | – | ✅<br>Random – |
| **`winsor=`**<br>Limits on extreme values | – | – | – | – | – | ✅<br>Random – |
| **`donate_by=`**<br>Donors from the same group | ✅ | ✅ | – | – | – | ✅<br>Random – |
| **`donate_list=`**<br>Another variable from the same donor | ✅ | ✅ | ✅ | ✅ | – | ✅<br>Random – |
| **`match_on=`**<br>Matching on more than one form of the variable | – | – | – | – | – | ✅<br>Random – |
| **`cv_folds=`**<br>Donors predicted by models fit to others | – | ⚪<br>pmm ✅ | – | – | – | ✅ |
| **`random_share=`**<br>Fit to a part of the donors | ✅ | ✅ | – | – | ✅ | ✅ |
| **`group_shrinkage_k=`**<br>Fixed shrinkage, with groups | – | – | – | – | – | – |
| **`categorical_feature=`**<br>A predictor as a category | – | ⚪ | – | – | – | – |
| **`steps=`**<br>A category in steps | ✅ | ✅<br>pmm 🔧<br>leaf 🔧 | – | – | – | – |
| **`tune=`**<br>Tuning, with a folder in Tuner(path_save_dir=) | – | – | – | – | – | – |
| **tune=, no folder**<br>Tuning, without one | – | – | – | – | – | – |
| **`weight=`**<br>A survey weight | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| **bootstrap off**<br>No bootstrap | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| **missing predictor**<br>A predictor with missing values | ✅ | ✅ | ✅ | ✅ | ❌ | ✅ |
| **text predictor**<br>A text predictor, in categorical= | ✅ | ✅ | ✅ | ✅ | ❌ | ✅ |
| **text, not declared**<br>A text predictor, without categorical= | ✅ | ✅ | ✅ | ✅ | ❌ | ✅ |
| **`By=`**<br>A model for each group | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| **`universe=`**<br>Only some people are asked | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| **`same_as=`**<br>Often the same as another answer | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| **`groups=`**<br>The other one in a couple as a predictor. Couples are drawn one at a time, if the model can | ✅ | ✅ | ⚪ | ⚪ | ✅ | ✅ |
| **two_part**<br>add_two_part() | – | – | ✅ | ✅ | ❌ | ✅ |

## Why

### 🔧 Could make sense, but isn't built. An error before the run starts

|  | Model | Message |
| --- | --- | --- |
| group_levels= | OrderedCategorical (leaf, pmm) | OrderedCategorical: group_levels= is for the default hot deck, without error= |
| knearest= | OrderedCategorical (default) | OrderedCategorical: group_levels= is for the default hot deck, without error= |
| steps= | OrderedCategorical (leaf, pmm) | OrderedCategorical: steps= is for the default hot deck, without error= |

### ⚪ Runs, but the setting doesn't change anything

|  | Model | Message |
| --- | --- | --- |
| categorical_feature= | OrderedCategorical (default, leaf, pmm) | It's for an estimator= that uses categories itself. The default forest splits the codes |
| cv_folds= | LightGBM, quantiles (Random); XGBoost (leaf); CatBoost (leaf); SklearnModel, trees (leaf); OrderedCategorical (default, leaf) | It's for matching on predictions, and leaf and the hot deck match on leaves |
| groups= | HotDeck; StatMatch | These only use their cells |
| knearest= | RandomForest (leaf); XGBoost (leaf); CatBoost (leaf); SklearnModel, trees (leaf); OrderedCategorical (leaf) | Everyone's donor is from their own leaf, so there's no number to choose. A warning says so |
| match_on= | Regression, Logit (pmm); LightGBM, binary (pmm) | A y/n is the same after any transformation |
| winsor= | Regression, Logit (pmm); LightGBM, binary (pmm) | A y/n has no extreme values |

### ❌ Doesn't make sense, so it's an error before the run starts

|  | Model | Message |
| --- | --- | --- |
| Any | LightGBM (leaf); LightGBM, binary (leaf); LightGBM, quantiles (leaf) | Parameters.LightGBM(): error=ErrorDraw.leaf matches people who are in the same leaves of a forest, and is for RandomForest(), XGBoost(), CatBoost(), OrderedCategorical(), or a SklearnModel() with trees (one that has .apply()). Use error=ErrorDraw.pmm |
| Any | OrderedCategorical (Random) | Parameters.OrderedCategorical(): error=ErrorDraw.Random isn't available, because a category plus a random error isn't a category. Leave out error=, or use ErrorDraw.pmm or ErrorDraw.leaf |
| Any | Regression, OLS (leaf); Regression, Logit (leaf) | Parameters.Regression(): error=ErrorDraw.leaf matches people who are in the same leaves of a forest, and is for RandomForest(), XGBoost(), CatBoost(), OrderedCategorical(), or a SklearnModel() with trees (one that has .apply()). Use error=ErrorDraw.pmm |
| Any | SklearnModel, ridge (leaf) | Parameters.SklearnModel(): error=ErrorDraw.leaf matches people who are in the same leaves of a forest, and is for RandomForest(), XGBoost(), CatBoost(), OrderedCategorical(), or a SklearnModel() with trees (one that has .apply()). Use error=ErrorDraw.pmm |
| Amount, Ordered category, y/n | Your own (SRMI.Imputer) (leaf) | the variable): error=leaf isn't available for Own |
| Amount | LightGBM, binary (Random, pmm) | the variable): it has values such as 70.10012834509435, and LightGBM's objective='binary' is for a yes/no. Use objective='regression' for an amount, or add_category() for a category |
| Amount | Multinomial | the variable): it has values such as 70.10012834509435, and Multinomial is for categories. Use LightGBM, or another model for amounts |
| Amount | Regression, Logit (Random, pmm) | the variable): it has values such as 70.10012834509435, and RegressionModel.Logit is for a yes/no. Use RegressionModel.OLS for an amount, or add_category() for a category |
| Ordered category | LightGBM, binary (Random, pmm) | the variable): it has values such as 4, and LightGBM's objective='binary' is for a yes/no. Use objective='regression' for an amount, or add_category() for a category |
| Ordered category | Regression, Logit (Random, pmm) | the variable): it has values such as 4, and RegressionModel.Logit is for a yes/no. Use RegressionModel.OLS for an amount, or add_category() for a category |
| Ordered category | TwoSampleRegression | the variable): it's a category, and TwoSampleRegression imputes values in between the answers. Leave out modeltype=, or use error=ErrorDraw.pmm |
| Ordered category | Regression, OLS (Random); LightGBM (Random); LightGBM, quantiles (Random); RandomForest (Random); XGBoost (Random); CatBoost (Random); SklearnModel, trees (Random); SklearnModel, ridge (Random); Your own (SRMI.Imputer) (Random) | the variable): it's a category, and error=ErrorDraw.Random adds an error to a prediction, which isn't one of the answers. Leave out modeltype=, or use error=ErrorDraw.pmm |
| Text category | Your own (SRMI.Imputer) | the variable) is String: predictions are for numbers and True/False variables. This one needs a model that returns Draws |
| Text category | CatBoost | the variable) is text (String), and CatBoost only imputes numbers and True/False variables. Use srmi.add_category('...'), or if the categories have an order, srmi.add_category('...', ordered=True, categories=[...]). In a Variable, use modeltype=Variable.ModelT |
| Text category | LightGBM (Random, pmm); LightGBM, binary (Random, pmm); LightGBM, quantiles (Random, pmm) | the variable) is text (String), and LightGBM only imputes numbers and True/False variables. Use srmi.add_category('...'), or if the categories have an order, srmi.add_category('...', ordered=True, categories=[...]). In a Variable, use modeltype=Variable.ModelT |
| Text category | RandomForest | the variable) is text (String), and RandomForest only imputes numbers and True/False variables. Use srmi.add_category('...'), or if the categories have an order, srmi.add_category('...', ordered=True, categories=[...]). In a Variable, use modeltype=Variable.Mo |
| Text category | Regression, OLS (Random, pmm); Regression, Logit (Random, pmm) | the variable) is text (String), and Regression only imputes numbers and True/False variables. Use srmi.add_category('...'), or if the categories have an order, srmi.add_category('...', ordered=True, categories=[...]). In a Variable, use modeltype=Variable.Mode |
| Text category | SklearnModel, trees; SklearnModel, ridge (Random, pmm) | the variable) is text (String), and SklearnModel only imputes numbers and True/False variables. Use srmi.add_category('...'), or if the categories have an order, srmi.add_category('...', ordered=True, categories=[...]). In a Variable, use modeltype=Variable.Mo |
| Text category | TwoSampleRegression | the variable) is text (String), and TwoSampleRegression only imputes numbers and True/False variables. Use srmi.add_category('...'), or if the categories have an order, srmi.add_category('...', ordered=True, categories=[...]). In a Variable, use modeltype=Vari |
| Text category | XGBoost | the variable) is text (String), and XGBoost only imputes numbers and True/False variables. Use srmi.add_category('...'), or if the categories have an order, srmi.add_category('...', ordered=True, categories=[...]). In a Variable, use modeltype=Variable.ModelTy |
| categorical_feature= | SklearnModel, trees | Parameters.SklearnModel(): ExtraTreesRegressor doesn't use categories itself, so it can't use categorical_feature=. Leave it out. Text, and categories in SRMI(categorical=, ordered=), become numbers in its model |
| categorical_feature= | SklearnModel, ridge (Random, pmm) | Parameters.SklearnModel(): Ridge doesn't use categories itself, so it can't use categorical_feature=. Leave it out. Text, and categories in SRMI(categorical=, ordered=), become numbers in its model |
| match_on= | CatBoost (leaf) | Parameters.CatBoost(): pmm's match_on isn't available with error=ErrorDraw.leaf. It's what error=ErrorDraw.pmm matches on |
| match_on= | LightGBM, quantiles (pmm) | Parameters.LightGBM(): pmm's match_on isn't available with quantiles, which have their own way to match donors |
| match_on= | RandomForest (leaf) | Parameters.RandomForest(): pmm's match_on isn't available with error=ErrorDraw.leaf. It's what error=ErrorDraw.pmm matches on |
| match_on= | SklearnModel, trees (leaf) | Parameters.SklearnModel(): pmm's match_on isn't available with error=ErrorDraw.leaf. It's what error=ErrorDraw.pmm matches on |
| match_on= | XGBoost (leaf) | Parameters.XGBoost(): pmm's match_on isn't available with error=ErrorDraw.leaf. It's what error=ErrorDraw.pmm matches on |
| missing predictor | Regression, OLS (Random, pmm); Regression, Logit (Random, pmm); SklearnModel, ridge (Random, pmm); TwoSampleRegression | the variable): ['x2'] is missing for some people, and this model can't use missing values. Impute them too, fill them in, or use a model that can, such as LightGBM |
| text predictor, text, not declared | TwoSampleRegression | the variable): TwoSampleRegression needs numbers as predictors, and ['text'] are categories |
| two_part | TwoSampleRegression | Variable.two_part(): modeltype=ModelType.TwoSampleRegression isn't a semicontinuous-shaped mean-regression/donation modeltype - supported: ['Regression', 'LightGBM', 'RandomForest', 'XGBoost', 'CatBoost', 'SklearnModel', 'HotDeck', 'StatMatch']. |
| y/n | LightGBM, quantiles (Random, pmm) | the variable) is boolean. Cannot run quantile regression (objective=quantile) in LightGBM with a boolean dependent variable. |
| y/n | Your own (SRMI.Imputer) (Random) | the variable): error=Random isn't available for Own with a True/False variable. Use error=pmm |
