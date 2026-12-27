# Imputing a Category with Many Values

**Status:** a design to discuss, written December 2026. Nothing here is implemented or tested, except where it says
"measured".

This is about unordered categories with dozens to hundreds of values, such as detailed occupation (about 500 codes),
industry or country of birth. A category like marital status, with a handful of values, already works.

## The goal

1. Find the characteristics that best tell the categories apart, as a classifier would.
2. Match each person with a missing category to the most similar people, judged by those characteristics.
3. Give them the category one of those people reported.

A category with 8 people in it doesn't need an estimate of its own. It should turn up among similar people about as often
as it does in the data.

## What we do now

`Multinomial` fits a `RandomForestClassifier`. For each person with a missing value, it pools everyone who shares a leaf
with them in any tree, and draws one of them.

This has the right shape: it's one model for all of the categories, and it draws from real people. There are two
problems when there are many categories:

- **Similarity is loose.** Someone who shares a leaf in one tree can be different in all of the others.
- **Memory.** Each tree stores a number for every category at every node. Measured with synthetic data, 20,000 donors and
  492 categories:

  | `min_samples_leaf` | Per tree | 100 trees |
  |---|---|---|
  | 1 (the default now) | 86 MB | 8.6 GB |
  | 5 | 16 MB | 1.6 GB |
  | 20 | 4 MB | 0.4 GB |

  That's for one completed file, and several are made at the same time. The 100-tree column is scaled up from 20 trees.

## The proposal

Match on the classifier's predicted probabilities, all of them together, instead of on shared leaves.

1. **Fit** a classifier for the category, using all of the other variables.
2. **Predict** the probability of every category for each person. For donors, use predictions from a model that didn't see
   them. Otherwise the model already knows their category, and they look more certain than the people they're matched to.
3. **Match** each person to the `k` donors with the closest set of probabilities (5 to 10), and draw one.

This is predictive mean matching, where the prediction is a list of probabilities instead of one number.

**Why it should work.** Write p(x) for the list of probabilities given characteristics x. Among people with the same
p(x), x has nothing more to say about the category. So matching on p(x) loses nothing that matters for drawing the
category, for the same reason that matching on a propensity score works. And because the values come from donors, the
probabilities don't have to be exactly right. They only have to put similar people together.

### Choices to make

| Choice | Start with | Why | Alternatives |
|---|---|---|---|
| Classifier | Random forest, with a larger minimum leaf | One tree covers every category, so the time doesn't multiply | A small neural network that reduces x to about 20 numbers, which could be matched on directly. Discriminant analysis, as a simple baseline |
| Donors' probabilities | Out-of-bag | Almost free with a forest | Cross-fitting, as for LightGBM. See the first risk below |
| Distance | Between the square roots of the probabilities (Hellinger) | With plain distance, the few common categories decide everything | Distance after reducing to 20 to 50 dimensions, if speed is a problem |
| How to pick the classifier | Log loss on held-out people | We need good probabilities. With 500 categories, the top guess is usually wrong, so accuracy says little | |

LightGBM isn't the starting point because it builds a separate tree for every category in every round: 500 categories and
100 rounds is 50,000 trees for each fit.

### Risks

- **Out-of-bag predictions are noisier than the ones for the people being imputed**, since each uses only the trees that
  left that person out. Noise in the match weakens relationships. In our tests of amounts, this seemed to be why random
  forests made regression coefficients 7% to 14% too small. If it happens here, use cross-fitting.
- **Only what's in the model is preserved.** If two occupations look alike in the model but differ in union membership,
  the imputed data will blur the difference. Anything that will be studied by occupation has to be a predictor, earnings
  above all.
- **Weak predictors are ignored.** Something that barely helps tell categories apart has little effect on the match. That's
  right for drawing the category given x, but it's worth checking for variables people care about.

## What we considered and set aside

- **Imputing the major group first, then the detailed code within it.** A wrong major group can't be undone, and major
  groups can hide real differences. A nursing supervisor (management) may have more in common with a registered nurse
  (healthcare) than with a food service manager.
- **One forest for the major, minor and detailed codes together.** It doesn't force the groups on the result, but it still
  rewards splits that separate them, so it has the same problem.
- **Grouping similar categories, and pulling small ones toward their group.** Two categories belong together if the people
  in them look alike, whatever their major group. That's a better way to group, but matching people directly doesn't need
  groups at all.
- **A multinomial logit.** It has a coefficient for every category and predictor, and often can't be fit (see below).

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
  into one number, chosen to be as related to the predictors as possible, and matches on that. This proposal is similar,
  with many numbers instead of one.
- [Clogg et al. (1991)](https://jpsm.umd.edu/publication/clogg%2C-cc%2C-rubin%2C-db%2C-schenker%2C-n%2C-schultz%2C-b%2C-and-weidman%2C-l-%281991%29%2C-multiple)
  is the closest real case. They imputed 1980 occupation and industry codes in 1970 census files with hundreds of small
  logistic regressions.

## How to test it

Use people in the CPS ASEC who reported their occupation, hide it for some of them, and impute it.

**The benchmark data needs a more detailed code first.** `population.py` has 23 detailed occupation groups (`dtocc`), which
is too few for this. Add the 4-digit census code.

1. **Compare classifiers** by log loss on held-out people. This is quick, and doesn't need any imputation.
2. **Compare methods:** the current `Multinomial`, the current one with a larger minimum leaf, and matching on
   probabilities, with out-of-bag and with cross-fit predictions.
3. **Judge them on what people would estimate**, not on how often the exact code is right:
   - the share of people in each occupation
   - average earnings by detailed occupation
   - the same for rare occupations, and for similar occupations in different major groups
   - regressions with occupation as a predictor
   - coverage, time and memory

Include 5,000 people as well as 50,000, since rare codes are the hard part.

## Open questions

- Should this replace the current matching in `Multinomial`, or be an option? If it does as well with few categories, one
  method is simpler.
- Should the default minimum leaf size go up now? The memory problem is there whatever we decide about matching.
- How should survey weights enter: in the classifier, in the choice among the `k` donors, or both?
- Should occupation and industry be imputed together, from the same donor? `donate_list=` can already do that, but the
  classifier would only be trained on one of them.
