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
- **`ordered=`** is for categories with an order. List them from lowest to highest. If they're numbers that are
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

## Issue 4: You want to decide what's imputed first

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
the models for college. If education were numbers, you could write the steps as `c("education") >= 2`. Don't use `>=`
with text, because it compares alphabetically.

A step can also be a category. For occupation, you could impute the major group first, such as professional or service:

```python
major_group = c("occupation").cut([3600, 4700, 6000])

srmi.add_category("occupation", universe="worked", no_value=0, steps=[major_group])
```

That leaves several occupations in each group. By default, people get the occupation of the person they were matched to
for the major group. To choose the occupation with another model within each group instead, add `split_within=True`.

## Issue 5: You only want to change one variable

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
