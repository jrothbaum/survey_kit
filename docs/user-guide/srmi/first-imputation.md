# 1. Your First Imputation

You describe each question on the survey with one line, and SRMI does the rest:

```python
srmi = SRMI(
    df,
    index="person_id",
    predictors=["age", "sex", "education"],
)
srmi.add_two_part("earnings", yn_var="worked")   # did you work? how much did you earn?
srmi.add("hours", parent="worked")               # asked only of people who worked
srmi.add("insured")                              # asked of everyone
srmi.run()

completed = srmi.df_implicates                   # the completed data, one per implicate
```

For each question, SRMI:

- imputes the missing (null) answers, and leaves the reported ones alone
- predicts them from `predictors` and all of the other questions
- keeps the answers consistent: someone imputed as not working gets no hours and no earnings
- picks a model. Unless you [say otherwise](choosing-models.md), that's
  [LightGBM](lightgbm.md)

## The words used here

| Word | What it means |
|---|---|
| **predictors** | Columns that are never missing and help guess the missing answers, like age |
| **parent** | The yes/no question that decides whether this one was asked |
| **implicate** | One completed copy of the data. The imputed answers differ between copies, which shows how unsure they are |
| **iteration** | One pass through all of the questions. Each pass uses the answers from the last one |

Questions are imputed in the order you add them. Add a parent before the questions that
depend on it. SRMI stops with an error if you don't.

## Add a question

Add one line before `srmi.run()`. Nothing else has to change: it's predicted from everything
else, and everything else is predicted from it.

```python
srmi.add_two_part("child_support", yn_var="gets_child_support")
```

## Walkthrough

=== "Code"
    ```python
    --8<-- "tutorials/srmi/add_1_first_imputation.py"
    ```

=== "Log"
    [View in separate window](../../tutorials/srmi/add_1_first_imputation.html){:target="_blank"}
    <iframe src="../../../tutorials/srmi/add_1_first_imputation.html"
        style="width: 100%; height: 800px; border: none;">
    </iframe>

**Next:** [Who Was Asked, Codes and Flags](who-was-asked.md)
