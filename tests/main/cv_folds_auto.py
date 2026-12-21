"""
cv_folds="auto" (cross_fit.fold_count): 3 folds with at least
AUTO_FOLDS_MIN_DONORS informative donors - nonzero values, or for a y/n
the rarer answer - otherwise 5. Integers pass through unchanged.
"""

import polars as pl

from survey_kit import logger
from survey_kit.imputation.utilities.cross_fit import AUTO_FOLDS_MIN_DONORS, fold_count

k = AUTO_FOLDS_MIN_DONORS


def frame(values) -> pl.DataFrame:
    return pl.DataFrame({"y": values})


assert fold_count(7, frame([1.0, 2.0]), "y") == 7
assert fold_count(0, frame([1.0, 2.0]), "y") == 0

#   Amounts: count the nonzero values
assert fold_count("auto", frame([1.5] * k), "y") == 3
assert fold_count("auto", frame([1.5] * (k - 1) + [0.0] * 10), "y") == 5

#   y/n: count the rarer answer, however many rows (also as floats, and lazy)
rare_yes = [1] * (k - 1) + [0] * (20 * k)
assert fold_count("auto", frame(rare_yes), "y") == 5
assert fold_count("auto", frame([1 - v for v in rare_yes]), "y") == 5
assert fold_count("auto", frame([1] * k + [0] * k), "y") == 3
assert fold_count("auto", frame([float(v) for v in rare_yes]).lazy(), "y") == 5

#   Booleans count as a y/n; labels count every donor
assert fold_count("auto", frame([v == 1 for v in rare_yes]), "y") == 5
assert fold_count("auto", frame(["a", "b"] * k), "y") == 3
assert fold_count("auto", frame(["a"] * (k - 1)), "y") == 5

#   An ordered category (not 0/1): every nonzero donor counts
assert fold_count("auto", frame([1, 2] * k), "y") == 3

logger.info("cv_folds_auto.py: all checks passed")
