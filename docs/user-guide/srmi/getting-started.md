# A Shortcut: `simple_model()`

If your file has one row per person, and no skip patterns or households to worry about, you don't have to add
variables one at a time. `simple_model()` finds every column with missing values and picks a model for each:

```python
from survey_kit.imputation.srmi import SRMI

srmi = SRMI.simple_model(
    df=df,
    index="person_id",
    replication=SRMI.Replication(n_implicates=5, n_iterations=10),
)
srmi.run()

completed = srmi.df_implicates
```

If you do have skip patterns or households, start with
[Setting Up an Imputation Model](first-imputation.md) instead.

It can't work out everything from the data. These are the things to tell it.

## Issue 1: Is it a number or a category?

Text columns are treated as categories, both when they're imputed and when they predict something else. Two things
it can't tell are that a number is really a category (1 = married, 2 = widowed), and that categories have an order:

```python
from survey_kit.imputation.variable import Variable

srmi = SRMI.simple_model(
    ...,
    classes={
        "education": Variable.Class.ordered_categorical,
        "marital": Variable.Class.unordered_categorical,
    },
    ordered_categories={"education": ["less than high school", "high school", "some college", "college"]},
)
```

Here `marital` is a number. If a number like that has no missing values and is only a predictor, list it in
`categorical_predictors=["region"]` instead.

Put IDs in `index=`, which keeps them in the results without imputing them or using them to predict. You can list
more than one. Leave out names and other free text. For text with hundreds of values, such as detailed occupation,
group them first.

## Issue 2: "Any? How much?"

Many people have no interest income. `yn_pairs=` imputes whether they have any, and then the amount for
people who do. Give it the amount and its yes/no variable:

```python
srmi = SRMI.simple_model(..., yn_pairs={"interest": "has_interest"})
```

## Issue 3: A column gives away the answer

Every column is used to predict every other column. If hours is 0 for everyone who isn't employed, it gives
away `employed`. Leave it out of that model, or out of all of them:

```python
srmi = SRMI.simple_model(
    ...,
    exclude={"employed": ["hours"]},
    exclude_global=["interview_notes"],
)
```

To look for any you missed, call `srmi.pre_check()` before `srmi.run()`. See
[Before you run](running-and-reviewing.md#before-you-run).

To impute only some of the columns, list them in `variables_to_impute=["income"]`.

## Issue 4: People in the same place are alike

People in the same state have things in common that aren't in your file. `group_levels=` estimates a
difference for each state. States with few people are pulled toward the overall average, so a handful of
unusual answers doesn't count for too much:

```python
srmi = SRMI.simple_model(..., group_levels="state")
```

For groups within groups, list them from largest to smallest, such as `["state", "county"]`. For separate groups, use a
list for each one, such as `[["state"], ["occupation"]]` (see [Categories](categories.md)). People with a
missing value are a group of their own. You need at least a few dozen groups for this to work well.

For yes/no variables, install `survey-kit[polyagamma]`.

Categories with many small groups, such as detailed occupations, are treated this way without asking. To turn that off,
use `auto_group_categoricals=False`.

## Check what it chose

Before you run it, look at the model and predictors for each variable:

```python
srmi.simple_model_summary()
```

To change a model, use `model=`. This uses a random forest for every number:

```python
srmi = SRMI.simple_model(
    ..., model={Variable.Class.continuous: Variable.ModelType.RandomForest}
)
```

## The full example

=== "Code"
    ```python
    --8<-- "tutorials/srmi/simple_model.py"
    ```

=== "Log"
    [View in separate window](../../tutorials/srmi/simple_model.html){:target="_blank"}
    <iframe src="../../../tutorials/srmi/simple_model.html"
        style="width: 100%; height: 800px; border: none;">
    </iframe>
