# Imputing a Category

**Status:** `Multinomial` and `OrderedCategorical` work this way as of December 2026. This is why, and what we tested.

Most of this is about unordered categories with dozens to hundreds of values, such as detailed occupation (about 500 codes),
industry or country of birth. The same method is used for a category with a handful of values, such as marital status.
[Ordered categories](#categories-with-an-order), such as education, and [imputing in steps](#in-steps) are at the end.

## The goal

1. Find the characteristics that best tell the categories apart, as a classifier would.
2. Match each person with a missing category to similar people, judged by those characteristics.
3. Give them the category one of those people reported.

A category with 8 people in it doesn't need an estimate of its own. It should turn up among similar people about as often
as it does in the data.

## How it works

It's a hot deck, and a random forest picks the cells. Each tree in the forest is like a flowchart: it asks a series of
questions, such as "Degree?" and "Under 40?", and ends at a small group of similar people, called a leaf.

1. **Fit** a few trees.
2. **Pick one tree at random** for each person with a missing category. Their cell is that tree and their leaf in it.
3. **Draw a donor** from the cell, in proportion to the weight.
4. **Throw the trees away** and fit the next few.

**Why one tree is enough.** Each tree has its own estimate of the odds that someone is a nurse, a cook and so on. Picking
a tree at random and then a person from its leaf gives the average of those odds over the whole forest. Each tree is also
fit to a different resample of the data, so the choice of tree carries some of the uncertainty about the model, which
multiple imputation needs.

**Weights** are used to fit the trees and to draw the donor. With the bootstrap on, as it is by default, that's the
bootstrap's weight.

**`donate_by=`** is part of the cell. If none of someone's leaves has a donor in their group, they get one of the 10 donors
in the group whose predicted probabilities are closest to theirs.

### Memory

A tree has a number for every category at every node, so a forest for 500 categories is gigabytes. We never need all of the
trees at once, so only as many as there are CPUs are kept. The trees are the same as they would be if they were fit together,
so the same seed gives the same results with any number of CPUs.

This needs scikit-learn's own forest. Intel's version (`sklearnex`) gives different trees when they're split up, and it wasn't any faster
for this.

### How many trees, and how big

The defaults are **25 trees**, each fit to at most **50,000 people**. The limit only matters for files with more donors than that,
and everyone who reported the category can still be a donor. To change them:

```python
Parameters.Multinomial(parameters={"n_estimators": 100, "max_samples": None})   # None: no limit
```

**More trees don't help.** In most uses of a forest, more trees are better because each person's prediction is an average over all of
them. Here each person only draws from one. **Bigger trees do help**, but memory is in proportion to the size of a tree times
the number fit at once. With 50,000 people (3 samples; columns as in the next section):

| Trees | People per tree | Memory | Time | Earnings | Education |
|---|---|---|---|---|---|
| 25 | 5,000 | 0.4 GB | 1.3s | -4.6% | -7.5% |
| 100 | 5,000 | 0.4 GB | 4.5s | -4.7% | -7.1% |
| 400 | 5,000 | 0.4 GB | 17.1s | -4.9% | -7.2% |
| 20 | 25,000 | 1.2 GB | 2.1s | -3.0% | -4.7% |

Memory and time for one completed file, with 4 CPUs and the CPS occupations below:

| People | At first: whole forest, 100 trees | 100 trees, a few at a time | Now: 25 trees, up to 50,000 people each |
|---|---|---|---|
| 10,000 | 6.0 GB, 2.5s | 0.6 GB, 2.7s | not run |
| 100,000 | not run | 2.4 GB, 18.3s | 2.4 GB, 4.4s |
| 300,000 | not run | not run | 2.8 GB, 8.4s |

The 300,000 people are the same records used three times, with small changes, so that row only says something about memory and time.

## What we tested

We used workers in the 2021, 2023 and 2025 CPS ASEC who reported their occupation, 524 of them in all, hid the occupation for about 30%
and imputed it. People with more education and higher earnings were more likely to have it hidden.

These are averages over 4 samples of 50,000 people, with 100 trees. The first three columns are how far a statistic was from the same
sample with nothing hidden, so 0% is best:

- **Earnings** and **education:** how much of the variation is between occupations.
- **Gender gap:** the difference in log earnings between men and women in the same occupation, with the same age and education.

| Donor drawn from | Smallest leaf | Earnings | Education | Gender gap | Time to match |
|---|---|---|---|---|---|
| Anyone | | -55% | -54% | +33% | 0.0s |
| **One random leaf** | **1** | **-2.2%** | **-3.8%** | **+1.1%** | **0.2s** |
| One random leaf | 20 | -8.0% | -9.9% | +4.8% | 0.2s |
| All of the person's leaves pooled (what we did before) | 1 | -1.7% | -3.4% | +0.9% | 0.4s |
| All of the person's leaves pooled | 20 | -11.3% | -13.1% | +6.4% | 0.4s |
| The 10 people who share the most leaves | 1 | -0.3% | -1.3% | +0.2% | 0.5s |
| The 10 people who share the most leaves | 20 | +0.2% | -1.0% | -0.1% | 2.3s |
| The 10 people with the closest probabilities | 20 | +0.8% | +0.2% | 0.0% | 10.4s |

- **Leaves should be small.** A larger minimum saves memory, but it weakens relationships.
- **One random leaf and pooling came out about the same.** Pooling counts a leaf with 40 people 10 times as much as a leaf with 4. We chose one
  random leaf because each tree has an equal say and it's simpler.
- **Drawing donors by weight** made no measurable difference to these statistics, compared with 4 samples of 10,000 people where every donor in the leaf was
  equally likely.
- **Intel's forest gave slightly stronger relationships than scikit-learn's**, by about 2 percentage points for earnings. That
  isn't always closer to the truth: with 8,000 people and occupations hidden at random, Intel's was 1.6% too strong and scikit-learn's 0.5% too weak.
- **The 10 people who share the most leaves** were a little closer with 50,000 people, but not with 5,000, where they overstated the
  earnings differences by 3% and one random leaf didn't. We didn't use it because nobody outside the 10 has any chance of being drawn, which could make confidence
  intervals too narrow.
- **Closest probabilities** were no better than that, and slower. The time grows with the square of the number of people.
- **Using only donors that the tree wasn't fit to** made no real difference.
- **With 5,000 people, every method made occupations look too different in age**, by about 35% to 40% with small leaves. Many occupations have only a few people
  in a sample that small.
- **A relationship that isn't in the model gets weaker.** Having a pension plan wasn't a predictor, and its differences between occupations were about 8% too
  small. Anything that will be studied by occupation has to be a predictor, earnings above all.

### Confidence intervals

We drew repeated samples, imputed 5 completed files for each, and counted how often the 95% confidence interval included the value for
everyone. The statistics are the share of people in each of the 20 largest occupations, and their average log earnings, share female and average education
code. Class of worker has 6 values, and we used all of them.

| Imputed | People | Trees | People per tree | Samples | Coverage | Nothing hidden |
|---|---|---|---|---|---|---|
| Occupation | 5,000 | 100 | no limit | 60 | 94.5% | 94.7% |
| Occupation | 5,000 | 25 | no limit | 60 | 94.5% | 94.7% |
| Occupation | 15,000 | 25 | no limit | 40 | 93.7% | 94.4% |
| Occupation | 15,000 | 25 | 5,000 | 40 | 94.0% | 94.4% |
| Class of worker | 5,000 | 100 | no limit | 60 | 94.9% | 95.3% |
| Class of worker | 5,000 | 25 | no limit | 60 | 94.6% | 95.3% |

Coverage is close to 95% throughout, and 25 trees did as well as 100. It could be lower in much larger files, where intervals are narrow enough for a small
bias to matter.

### What we haven't tested

- Coverage with more than 15,000 people, for rare occupations, or for regressions with occupation as a predictor.
- Many more predictors. These tests used about 20. Each split looks at a random few, so a lot of irrelevant ones could make matches worse.
- Occupation imputed together with other missing variables, over several iterations.
- Occupation and industry from the same donor. `donate_list=` does that, but the trees only learn to tell occupations apart.

## What we considered and set aside

- **Imputing the major group first, then the detailed code within it,** as the default. It's an option (see
  [In steps](#in-steps)). A wrong major group can't be undone, and major groups can hide real differences. A nursing supervisor (management) may have more in common with a registered nurse
  (healthcare) than with a food service manager.
- **One forest for the major, minor and detailed codes together.** It doesn't force the groups on the result, but it still
  rewards splits that separate them, so it has the same problem.
- **Grouping similar categories, and pulling small ones toward their group.** Two categories belong together if the people
  in them look alike, whatever their major group. That's a better way to group, but matching people directly doesn't need
  groups at all.
- **A multinomial logit.** It has a coefficient for every category and predictor, and often can't be fit (see below).

## Categories with an order

`OrderedCategorical` is the same hot deck, but its trees use the order. They don't predict the category. They predict the answers to
"at least the second one?", "at least the third one?" and so on, all in the same tree. Taking the lowest for the highest gets all of those
wrong, and taking it for its neighbor gets one wrong. The categories don't have to be equally far apart, and people who could be at
either end look different from people in the middle.

We compared it with the alternatives on education (5 levels, and all 16 in the CPS) and self-rated health (5 levels). These are 48
samples of 5,000 workers with about 30% hidden, more often for people with high earnings. The statistics are each level's share, its
average earnings, age and share female, regressions of earnings on it and the other way around, and how spread out it is for
people with low and high earnings.

- **Coverage** is how often the 95% confidence interval included the value for everyone.
- **Slope** is how far the relationship with earnings was from the same samples with nothing hidden.

| | Education, 5 levels | | Education, 16 levels | | Health | | Time (health) |
|---|---|---|---|---|---|---|---|
| | Coverage | Slope | Coverage | Slope | Coverage | Slope | |
| Nothing hidden | 95.1% | | 93.6% | | 95.5% | | |
| **Trees on "at least" each level** | **94.5%** | **-3.4%** | **93.8%** | **-3.4%** | **95.2%** | **-7.6%** | **0.3s** |
| `Multinomial`, without the order | 95.0% | -3.6% | 93.7% | -3.4% | 95.8% | -7.8% | 0.3s |
| Average rank, random forest (`error=pmm`) | 95.1% | -0.9% | not run | | 96.0% | -9.3% | 0.3s |
| Average rank, LightGBM | 95.1% | -2.2% | not run | | 94.9% | -12.6% | 0.3s |
| One y/n for each level in turn, logit | 93.5% | -4.3% | not run | | 94.5% | -11.3% | 0.4s |
| One y/n for each level in turn, LightGBM | 94.5% | -3.2% | not run | | 93.8% | -13.0% | 0.6s |
| One y/n for each level in turn, forest | 92.7% | -5.2% | 92.5% | -7.0% | 94.5% | -10.7% | 0.8s |
| `OrderedCategorical` before December 2026 | 70.1% | +12.7% | 80.9% | +13.1% | 58.2% | +32.3% | 0.9s |

- **There was a bug before.** It matched on the average rank, but predicted each donor with a forest that was fit on them. That puts
  donors too close to their own answers, so people were matched to the wrong ones. Now donors are predicted by trees that didn't use them.
- **Using the order made little difference** compared with `Multinomial`, with 1,000 people as well as 5,000. We use it because it doesn't
  cost anything.
- **Matching on the average rank does as well, done right.** It's still available. It isn't the default because it treats the levels as equally
  far apart and can't tell the ends from the middle.

## In steps

`steps=` splits the categories in an order you choose. Each step has a forest of its own for each group it splits, and the value comes
from the donor in the last step. With `split_within=True`, another forest chooses within each group that has more than one category
left. For occupation, with the 22 major groups as the only step:

| | 5,000 people (48 samples) | 15,000 people (24 samples) | Time with 15,000 |
|---|---|---|---|
| Nothing hidden | 94.6% | 94.2% | |
| One model | 94.4% | 93.4% | 2.5s |
| Major group, and the donor's occupation | 94.5% | 93.4% | 0.9s |
| Major group, then a forest in each one | 94.5% | 93.9% | 1.9s |

It was no less accurate, and faster without a forest in each group. More steps can be worse: see "one y/n for each level" above. The
table is from a test with separate variables for the group and the occupation. `steps=` itself covered 94.5% with 5,000 people, both ways.

## What others have found

There isn't much on hundreds of categories. In these studies, "many" often means just over ten. This is from a short
search, not a full review.

- [Akande, Li and Reiter](https://arxiv.org/abs/1508.05918) compared methods with American Community Survey data. The
  default multinomial logit in `mice` couldn't be fit when variables had many levels. Single trees (CART) and a Bayesian
  mixture model both worked with those variables included.
- [Lang and Wu (2017)](https://research-portal.uu.nl/en/publications/a-comparison-of-methods-for-creating-multiple-imputations-of-nomi/)
  found the opposite order: the logit did best, and CART did poorly in most of their conditions.
- [Wang et al.](https://arxiv.org/abs/2103.09316) found that random forests were no better than CART, and recommended CART
  over two deep learning methods.
- `mice`'s [predictive mean matching](https://cran.r-project.org/web/packages/mice/refman/mice.html) now turns a category
  into one number, chosen to be as related to the predictors as possible, and matches on that. Ours uses
  groups of similar people instead of one number.
- `mice`'s random forest method pools the donors from all of a person's leaves, as we did before.
- [Clogg et al. (1991)](https://jpsm.umd.edu/publication/clogg%2C-cc%2C-rubin%2C-db%2C-schenker%2C-n%2C-schultz%2C-b%2C-and-weidman%2C-l-%281991%29%2C-multiple)
  is the closest real case. They imputed 1980 occupation and industry codes in 1970 census files with hundreds of small
  logistic regressions.
