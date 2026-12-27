# To do

## Handle text columns in imputation

Text columns with an obvious meaning crash partway through a run, with an error that doesn't name the column
(`could not convert string to float: 'div'`).

What happens now, with `marital` (text, has missing values) and `sex` (text, complete):

| Setup | Result |
|---|---|
| `simple_model(df)` | `marital` is classed as `continuous`, then crashes. The same if it's a pandas categorical |
| `simple_model(classes={"marital": unordered_categorical})` | Crashes on `sex` |
| The same, with `categorical_predictors=["sex"]` | Works |
| `add("marital", no_value="")` with the default model | Crashes |
| `add()` with `Multinomial` or `Regression`, and `sex` in `predictors=` | Crashes, unless the model is a formula with `C(sex)` |
| `add()` a number with LightGBM, and `sex` in `predictors=` | Works |

To do:

- [ ] `simple_model()`: class text, categorical and enum columns as `unordered_categorical`, never `continuous`
- [ ] Text predictors: treat them as categories in every model type, without `C()` or `categorical_predictors=`
- [ ] `add()`: use a model for categories by default when the variable is text
- [ ] If a column still can't be used, stop before the run starts, and name the column and the fix
- [ ] Docs: a short "Preparing your data" section (nulls, True/False, text and categories)
- [ ] Tests for each row of the table, with polars and pandas
