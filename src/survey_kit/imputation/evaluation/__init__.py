"""
Imputation evaluation: impose known missingness on complete data,
impute, and score the resulting estimates against the truth.

    missingness.Missingness   MCAR / MAR / MNAR logistic mechanisms with a
                              target rate and standardized strength
    scoring.score             bias, SE ratio and coverage across
                              Monte Carlo replications
    scoring.summarize_scores  the same, pooled across estimands
    validation.Validation     what SRMI.validate() found: one run, with some of
                              the reported answers hidden

Estimates come in through StatCalculator.to_long() and
MultipleImputation.to_long().
"""

from .missingness import Missingness
from .scoring import score, summarize_scores
from .validation import Validation

__all__ = ["Missingness", "score", "summarize_scores", "Validation"]
