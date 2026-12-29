"""
group_levels= for the category hot decks (Parameters.Multinomial() and
OrderedCategorical()): how each group's donors answered, as predictors.

A tree hardly uses a category with hundreds of values as 0/1 columns: each
split can only separate one of them, often a handful of people. An effect for
each group, such as the share of an occupation's donors with a college degree,
is one column that separates all of them at once. Small groups' effects are
shrunk toward the group they're in, e.g. an occupation's toward its major
group's (random_intercepts.fit_random_intercepts: nested random intercepts,
with their variances by maximum likelihood).

It doesn't depend on the order of the groups or on their codes.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import polars as pl

from .random_intercepts import NestedGroups, _posterior_at, encode_nested_groups, fit_random_intercepts

#   Donors' own answers aren't in their own group's effect: each fold's come
#       from the others
_FOLDS = 5
#   With more answers than this (occupations), the effects are for the
#       combinations of them that differ the most between groups
_MAX_EFFECTS = 10
#   Precise enough for a predictor
_TOLERANCE = 1e-4


def _answers(y: np.ndarray) -> np.ndarray:
    """0/1 columns, one for each answer (one is enough for two), or y's own columns."""
    if y.ndim == 2:
        return y.astype(float)
    codes = np.unique(y, return_inverse=True)[1].ravel()
    if codes.max(initial=0) < 2:
        return codes[:, None].astype(float)
    return np.eye(codes.max() + 1)[codes]


def _reduce(answers: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """At most _MAX_EFFECTS columns: the principal components of the groups' averages."""
    if answers.shape[1] <= _MAX_EFFECTS:
        return answers
    n = np.bincount(codes)
    totals = np.zeros((len(n), answers.shape[1]))
    np.add.at(totals, codes, answers)
    some = n > 0
    averages = totals[some] / n[some, None] - answers.mean(axis=0)
    directions = np.linalg.svd(np.sqrt(n[some, None]) * averages, full_matrices=False)[2]
    return answers @ directions[:_MAX_EFFECTS].T


def _effects(groups: NestedGroups, answer: np.ndarray, rows: np.ndarray, variances_of=None):
    """
    Every finest group's effect on one column of the answers, from these donors. variances_of: a fit to use the
    variances of, instead of estimating them. (Leaving out a fold hardly changes them, and they're the slow part.)
    """
    codes = [level[rows] for level in groups.codes_model]
    some = replace(groups, codes_model=codes)
    y = answer[rows]
    average = y.mean()
    if variances_of is None:
        fit = fit_random_intercepts(some, y - average, np.ones(len(y)), tol=_TOLERANCE)
    else:
        fit = _posterior_at(some, y - average, np.ones(len(y)), variances_of)
    return average + fit.mean_v[-1], fit


def group_effects(
    df_donors: pl.DataFrame,
    df_recipients: pl.DataFrame,
    group_levels: list[str],
    y: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """
    The donors' and the recipients' effects, one column for each answer.

    group_levels are nested, from largest to smallest, and y is what the trees
    predict: the category, or a 0/1 column for each "at least this one".
    """
    groups = encode_nested_groups(df_donors, df_recipients, group_levels)
    #   (the largest groups say best which answers differ between groups)
    answers = _reduce(_answers(y), groups.codes_model[0])
    n = len(answers)
    fold = rng.permutation(n) % min(_FOLDS, n)
    out_donors = np.empty(answers.shape)
    out_recipients = np.empty((df_recipients.height, answers.shape[1]))
    finest, finest_recipients = groups.codes_model[-1], groups.codes_impute[-1]
    for j, answer in enumerate(answers.T):
        effect, fit = _effects(groups, answer, np.arange(n))
        out_recipients[:, j] = effect[finest_recipients]
        for k in range(fold.max() + 1) if n > 1 else []:
            mine = fold == k
            effect, _ = _effects(groups, answer, np.flatnonzero(~mine), variances_of=fit)
            out_donors[mine, j] = effect[finest[mine]]
    if n == 1:
        out_donors[:] = answers
    return out_donors, out_recipients
