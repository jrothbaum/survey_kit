# 3. Categories

Some answers are amounts, such as earnings. Others are categories, such as a level of education or an occupation.
Categories need a different kind of model: an occupation code of 4720 isn't twice 2360, and the average of a cashier and
a carpenter isn't a secretary.

This page imputes two of them:

- **Education**, which has an order. College is more education than high school.
- **Occupation**, which doesn't, and has many categories.

## Issue 1: Which columns are categories?

List them when you set up the SRMI, and then add them like anything else:

```python
srmi = SRMI(
    df,
    index=["household_id", "person_number"],
    predictors=["age", "sex", "region"],
    categorical=["occupation", "region"],
    ordered={"education": ["no diploma", "high school", "some college", "college"]},
)
srmi.add("education")
srmi.add_two_part("earnings", yn_var="worked")
srmi.add("occupation", universe="worked", no_value=0)
```

- **`categorical=`** is for categories without an order, as text or as codes. Without it, the codes would be treated as
  amounts.
- **`ordered=`** is for categories with an order. If the column is a string, you can list them from lowest to highest (as above). If they're numbers that are
  already in order, only name the column: `ordered=["education"]`.
- **`no_value=`** is what to use for people who weren't asked, and you need it with `universe=`. Here, people who
  don't work have an occupation of 0.

Yes/no variables don't need any of this.

## Issue 2: How is a category imputed?

With the answer of someone similar who answered. SRMI builds decision trees that split people into small groups with
similar answers, such as women in their 30s with a college degree and high earnings. To impute someone's occupation, it
picks one of the trees at random, finds the group they're in, and takes the occupation of someone in that group.

That's why it works with hundreds of occupations: it doesn't need a probability for each one, and it never imputes
an occupation that nobody reported.

If the categories have an order, the trees use it. They look for what separates people who at least finished high
school from those who didn't, people with at least some college from those without, and so on. So SRMI knows that "high school" is closer to "some college" than to
"college".

## Issue 3: Categories predict other things, too

Education and occupation also help predict earnings. SRMI passes them to each model in the way it needs. For example,
LightGBM gets occupation as a category and education as its place in the order, and a regression gets a 0/1 column for each
category of both.

The exception is a formula you write yourself, which is used as it is. Use `C()` for the categories:

```python
srmi.add("hours", universe="worked", model="~age + C(education) + C(occupation)")
```

## Issue 4: A predictor has hundreds of categories

Education depends on occupation, but with hundreds of occupations, many have only a few people in them. Three nurse
midwives can't tell you much about the education of nurse midwives, but other healthcare workers can help.

SRMI handles this for you. If a category in `categorical=` has many small groups, it isn't used like the other
predictors. Instead, each group gets its own effect in every model, and the fewer people it has, the more it's pulled
toward the average. You don't have to know which groups are big enough. To turn it off, use
`SRMI(auto_group_categoricals=False)`.

You can do better if you know more about the groups, such as which major occupation each one is in. That's what
`group_levels=` is for.

### Groups within groups: one list

Each occupation is part of a major occupation, so list both columns, from the largest groups to the smallest:

```python
occupation_groups = ["major_occupation", "occupation"]

srmi.add("education", group_levels=occupation_groups)
srmi.add_two_part("earnings", yn_var="worked", group_levels=occupation_groups)
srmi.add_two_part("social_security", yn_var="has_social_security")
srmi.add("occupation", universe="worked", no_value=0, in_every_model=False)
```

Each occupation gets its own effect on education and earnings. An occupation with many people mostly speaks for itself, and
one with only a few is pulled toward its major occupation. You choose the groups for each variable. Here, Social Security
doesn't use occupation at all: `in_every_model=False` means it's only in the models that list it in `group_levels=`.

In `add_two_part()`, `group_levels=` is for the amount. For the yes/no as well, add
`yn_parameters=Parameters.LightGBM(group_levels=occupation_groups)`. Groups for a yes/no need `survey-kit[polyagamma]`.

`major_occupation` is a column in your data. You don't have to impute it: when an occupation is imputed, its major
occupation is filled in.

Geography is another good candidate, such as `["state", "county"]`. People in the same place have a lot in common, and many
counties have only a few people in a survey.

### Separate groups: a list of lists

Earnings depend on industry, too. Industries aren't part of occupations, so they get their own list:

```python
srmi.add_two_part(
    "earnings",
    yn_var="worked",
    group_levels=[
        ["major_occupation", "occupation"],
        ["major_industry", "industry"],
    ],
)
```

Now each person's earnings depend on the effect of their occupation plus the effect of their industry. Within each list, the
groups still go from most general to most specific (i.e. the second set are nested in the first) to smallest. The order of the two lists doesn't matter (i.e. occupation vs. industry).

You indicate whether there's nesting using brackets:

| `group_levels=` | What it means |
|---|---|
| `["major_occupation", "occupation"]` | Occupations, each within its major occupation |
| `[["occupation"], ["industry"]]` | An effect for each occupation, plus one for each industry |
| `["industry", "occupation"]` | An effect for each industry, and one for each occupation within it: nurses in hospitals and nurses in schools are different groups |

## Issue 5: The variable is often the same as another one (i.e. occupation last year and last week)

Most people have the same occupation as last year. If you have both answers, use `same_as=`:

```python
srmi.add("occupation", universe="worked", no_value=0, same_as="occupation_last_year")
```

SRMI first imputes whether the occupation is the same. If it is, it's copied. The rest are imputed with the usual model, fit to everyone. If the
occupation wasn't the same, it's never the old one.

If both have missing values, use it for each one:

```python
srmi.add("occupation_last_year", universe="worked_last_year", no_value=0, same_as="occupation")
srmi.add("occupation", universe="worked", no_value=0, same_as="occupation_last_year")
```

It works for amounts as well, such as rent or an hourly wage.

## Issue 6: You want to decide what's imputed first

One model for the whole variable is usually enough. But you may want to impute a category in steps: did they finish high
school? If so, did they go to college? If so, did they finish? Use `add_category()` and list the steps:

```python
import polars as pl

c = pl.col

srmi.add_category(
    "education",
    steps=[
        c("education") != "no diploma",
        c("education").is_in(["some college", "college"]),
        c("education") == "college",
    ],
)
```

Each step has its own model, and only uses people it still matters for. Someone who didn't finish high school isn't in
the models for college. If education were numbers, you could write the steps as `c("education") >= 2`.

It's also useful for numbers when many people give the same few answers, such as weeks worked last year. Most people work
all 52, and then the question is how many the others worked:

```python
srmi.add_category(
    "weeks",
    ordered=True,
    universe="worked",
    no_value=0,
    steps=[c("weeks") == 52, c("weeks") >= 40, c("weeks") >= 26],
    split_within=True,
)
```

For hours, you could start with `c("hours") == 40`. `split_within=True` uses another model at the end, to choose the number of
weeks for everyone who didn't work all 52.

When the category is ordered and every step is a yes/no, as here, the steps use LightGBM, like any other yes/no. To use
the category model instead, add `modeltype=Variable.ModelType.OrderedCategorical`.

A step can also be a category. For occupation, you could impute the major group first, such as professional or service:

```python
major_group = c("occupation").cut([3600, 4700, 6000])

srmi.add_category("occupation", universe="worked", no_value=0, steps=[major_group])
```

That leaves several occupations in each group. By default, people get the occupation of the person they were matched to
for the major group. To choose the occupation with another model within each group instead, add `split_within=True`.

## Issue 7: You only want to change one variable

`add_category()` also works without `categorical=` or `ordered=`. If you use both, `add_category()` wins.

```python
srmi.add_category("marital")
srmi.add_category("health", ordered=True)
```

## The full example

It imputes education and occupation with one model for each, and then in steps. The survey is made up, so we know what
everyone would have answered. At the end, the example compares the completed files to that.

- **The shares are close** for every level of education and every occupation, both ways.
- **Occupation still goes with education.** Most workers with a college degree are in professional occupations, and
  almost none without a diploma are.

=== "Code"
    ```python
    --8<-- "tutorials/srmi/add_3_categories.py"
    ```

=== "Log"
    [View in separate window](../../tutorials/srmi/add_3_categories.html){:target="_blank"}
    <iframe src="../../../tutorials/srmi/add_3_categories.html"
        style="width: 100%; height: 800px; border: none;">
    </iframe>

**Next:** [Households and Couples](households-and-couples.md)
