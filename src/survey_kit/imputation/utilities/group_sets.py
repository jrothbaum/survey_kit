"""
What group_levels= can be: one set of nested groups, from largest to smallest
(["major_occupation", "occupation"]), or a list of separate sets, whose effects
are added together ([["major_occupation", "occupation"], ["major_industry",
"industry"]]).
"""

from __future__ import annotations

from ... import logger


def group_sets(group_levels) -> list[list[str]]:
    """The separate sets of nested groups, each one's columns from largest to smallest."""
    if not group_levels:
        return []
    if isinstance(group_levels, str):
        return [[group_levels]]
    group_levels = list(group_levels)
    names = [isinstance(level, str) for level in group_levels]
    lists = [isinstance(level, (list, tuple)) for level in group_levels]
    if all(names):
        return [group_levels]
    problem = None
    if any(names) and any(lists):
        problem = "it has both names and lists. For separate groups, put each one in a list: [['state'], ['occupation']]"
    elif not all(lists):
        problem = "it has to be the names of columns, or lists of them"
    else:
        sets = [list(levels) for levels in group_levels]
        if not all(sets) or not all(isinstance(level, str) for levels in sets for level in levels):
            problem = "each list in it has to have the names of columns, from the largest group to the smallest"
        elif len({tuple(levels) for levels in sets}) < len(sets):
            problem = "it has the same list twice"
    if problem:
        message = f"group_levels={group_levels}: {problem}"
        logger.error(message)
        raise ValueError(message)
    return sets


def group_columns(group_levels) -> list[str]:
    """All of the columns in group_levels=, once each."""
    return list(dict.fromkeys(level for levels in group_sets(group_levels) for level in levels))


def as_given(sets: list[list[str]]) -> list:
    """group_sets() back to group_levels=: a list of names if there's only one set."""
    return sets[0] if len(sets) == 1 else sets


def describe(group_levels) -> str:
    """How group_levels= is read, for the log."""
    return " + ".join(" within ".join(reversed(levels)) for levels in group_sets(group_levels))
