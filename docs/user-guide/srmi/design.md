# Design Decisions

These are the main choices we made in designing SRMI, and how each one might help you. The defaults can all be
changed.

## You don't have to write out the model

By default, each variable is predicted by LightGBM, using your predictors and the other variables. It looks for
curves and interactions by itself.

**How it helps:** you don't need to know ahead of time that earnings rise with age and then fall, or that a degree
pays off more in some jobs. You also don't have to choose a short list of predictors for each variable, which is a lot
of work when there are dozens of them.

If you do know the model you want, you can use a regression, a hot deck or another method, and a different one for each
variable. See [Choosing Models](choosing-models.md).

## Common pitfalls are handled for you

Some problems are easy to miss until you look closely at the results, so the defaults handle them:

| The pitfall | What SRMI does | To turn it off |
|---|---|---|
| A category has many small groups, such as detailed occupations, and the model learns their noise | Each group gets its own effect, and small ones are pulled toward the average | `SRMI(auto_group_categoricals=False)` |
| People who live together are imputed as if they were strangers | With `household=`, others' answers help to predict the same question, and you choose what else about them does | `add(..., same_question=False)` for one variable, or `Household(..., same_question=False)` for all of them |
| A flexible model fits the people it's seen too well | Predictions come from models that haven't seen them | `Parameters.LightGBM(cv_folds=0)` |
| A small sample has too little information for a detailed model | Simpler models when fewer people answered | Your own settings, in `Parameters.LightGBM(parameters=...)` |

**How it helps:** you don't have to know about each one ahead of time, or how many people in a group are enough.

## Imputed values are ones that people reported

By default, someone who skipped a question gets the answer of a person with a similar prediction, not the prediction
itself.

**How it helps:** amounts keep their usual features, such as round numbers, and there are no impossible values, such as
negative hours. See [LightGBM Settings](lightgbm.md#how-a-value-is-chosen).

## You say who was asked, once

`universe="worked"` says that only workers were asked a question. SRMI works out the rest: who gets a value, who can be
matched to whom, and which variables can't be used to predict each other.

**How it helps:** the answers agree with each other, so nobody has hours but no job. This matters more as the number of
follow-up questions grows. See [Who Was Asked](who-was-asked.md).

## Households and couples are part of the setup

You describe who belongs together. SRMI then uses people's answers to a question to predict those of the others in their
household, imputes one person before the next, and gives everyone in a household the same answer to a household question.
If you ask it to, it also looks for amounts that couples share, such as interest on a joint account.

You choose what else goes in the models: the spouse's earnings, or the number of children. Something is only in every
model if you say so, as each one is another predictor for every variable.

**How it helps:** correlations within couples and households are easier to handle, without reshaping your data. Imputed
couples and households look more like real ones, and so does anything you calculate from them,
such as household income. If your data has no groups, leave this out. See
[Households and Couples](households-and-couples.md).

## Common needs are settings, and the rest is open

Skip patterns, amounts that are often 0, and values that were already filled in are each handled by an option. For
anything else, you can run your own expressions or functions before or after a variable is imputed.

**How it helps:** the code is mostly a description of your data, so it's shorter and easier to check. See
[Your Own Steps](transforms.md).

## Large files and long runs are expected

The completed files are made at the same time, with limits on CPUs and memory if you set them. If you give the run a
folder, it saves its progress after every iteration.

**How it helps:** you can use many predictors and many variables, and pick up where you left off if a run is
interrupted. See [Running and Checking](running-and-reviewing.md).

## Problems should be easy to see

If a model fails, the run stops and says which variable it was. Smaller problems are listed in `srmi.warnings()`.
`srmi.pre_check()` looks for common setup mistakes before you run, and there are plots for whether the run has settled
and whether the values look reasonable.

**How it helps:** you find out about a mistake before you use the results. See
[Running and Checking](running-and-reviewing.md#before-you-run).

## Validation should be easy

The best test of an imputation is to hide answers you know, impute them, and compare. It's also a lot of work to set up, so
it's easy to skip. `srmi.validate()` does it in one call, with the models you've already set up, and lists the estimates
that are clearly off first.

**How it helps:** you see what your models get wrong, such as a relationship that's too weak, before you rely on it. You can
also ask how they'd do if a whole group hadn't answered. See [Validation](validation.md).

It shows how well your models do for people like the ones who answered. It can't tell you whether the people who didn't
answer are different in ways that the predictors miss. A few estimates will be off by chance, and with only 2 or 3
completed files, the intervals are rough. A predictor you calculated from an answer before `add()`, such as a total, still
has the hidden answer in it, so the results would look better than they are.
