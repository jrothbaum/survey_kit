"""
Predictive mean matching: for each recipient, pick one donor at random from
the knearest donors closest on a single match value (the model's
prediction), optionally only among donors in the recipient's own donate_by
group.

pmm always matches on one number, so instead of a k-d tree this sorts the
donors and binary-searches each recipient's position: in one dimension a
recipient's k nearest donors all lie within k places of that position on
either side. All groups are matched in one vectorized pass (sorted by
group, then value), so many small donate_by groups cost no per-group work.

A group with fewer donors than knearest matches among all of its donors
(k is capped per group). A group with no donors at all is an error - see
match_nearest.
"""

from __future__ import annotations

import numpy as np
import polars as pl


def group_codes(
    df_donor_groups: pl.DataFrame, df_recipient_groups: pl.DataFrame
) -> tuple[np.ndarray, np.ndarray, pl.DataFrame]:
    """
    Integer group codes shared by donors and recipients (missing values are
    a group of their own, as polars' group_by/partition_by treat them).
    Returns (donor codes, recipient codes, one row of group keys per code).
    """
    n_donors = df_donor_groups.height
    keys = df_donor_groups.columns
    df_groups = (
        pl.concat([df_donor_groups, df_recipient_groups.select(keys)], how="vertical_relaxed")
        .with_row_index("___row___")
        .group_by(keys, maintain_order=True)
        .agg(pl.col("___row___"))
        .with_row_index("___code___")
    )
    codes = (
        df_groups.select("___code___", "___row___")
        .explode("___row___")
        .sort("___row___")["___code___"]
        .to_numpy()
        .astype(np.int64)
    )
    return codes[:n_donors], codes[n_donors:], df_groups.select(keys)


def match_nearest(
    donor_values: np.ndarray,
    recipient_values: np.ndarray,
    knearest: int,
    rng: np.random.Generator,
    donor_groups: np.ndarray | None = None,
    recipient_groups: np.ndarray | None = None,
    chunk_size: int = 50_000,
) -> tuple[np.ndarray, np.ndarray]:
    """
    For each recipient, a donor drawn at random from the k donors (in its
    group, if groups are given) closest on the match value, where k is
    knearest capped at the group's donor count.

    Parameters
    ----------
    donor_values, recipient_values : np.ndarray
        The match value (1-D). Break ties before calling (e.g. jitter) if
        tied donors should be chosen among at random.
    knearest : int
    rng : np.random.Generator
    donor_groups, recipient_groups : np.ndarray | None
        Integer group codes (see group_codes), or None for one group.
    chunk_size : int
        Recipients per chunk for the window step (bounds its memory).

    Returns
    -------
    (donor row index for each recipient, the k each recipient used)

    Raises
    ------
    ValueError
        If any recipient's group has no donors - the caller should report
        which groups (see Impute._find_nearest_neighbor).
    """
    donor_values = np.asarray(donor_values, dtype=float)
    recipient_values = np.asarray(recipient_values, dtype=float)
    n_recipients = len(recipient_values)
    if donor_groups is None:
        donor_groups = np.zeros(len(donor_values), dtype=np.int64)
        recipient_groups = np.zeros(n_recipients, dtype=np.int64)
    if n_recipients == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    n_groups = int(max(donor_groups.max(initial=-1), recipient_groups.max()) + 1)
    n_in_group = np.bincount(donor_groups, minlength=n_groups)
    if np.any(n_in_group[recipient_groups] == 0):
        raise ValueError("recipients in a group with no donors")
    group_start = np.concatenate([[0], np.cumsum(n_in_group)[:-1]])

    #   Donors sorted by (group, value); each group is a contiguous slice
    order = np.lexsort((donor_values, donor_groups))
    sorted_values = donor_values[order]

    #   Each recipient's insertion position within its group's slice: the
    #       number of the group's donors with a smaller value. Sorting donors
    #       and recipients together by (group, value), that's the running
    #       count of donors before the recipient, less the donors in earlier
    #       groups.
    all_values = np.concatenate([donor_values, recipient_values])
    all_groups = np.concatenate([donor_groups, recipient_groups])
    is_donor = np.concatenate(
        [np.ones(len(donor_values), dtype=np.int64), np.zeros(n_recipients, dtype=np.int64)]
    )
    #   Donors before recipients on exact ties - either is fine, ties are
    #       broken by the caller's jitter
    merged = np.lexsort((1 - is_donor, all_values, all_groups))
    donors_before = np.cumsum(is_donor[merged]) - is_donor[merged]
    position = np.empty(len(merged), dtype=np.int64)
    position[merged] = donors_before
    position = position[len(donor_values) :] - group_start[recipient_groups]
    del all_values, all_groups, is_donor, merged, donors_before

    #   Window of up to 2k donors around that position, within the group,
    #       then the k closest and one of them at random. Done in chunks of
    #       recipients: the window arrays are (recipients x 2 * knearest),
    #       several hundred bytes per recipient all at once, so chunking
    #       keeps the peak fixed whatever the data size.
    n_group = n_in_group[recipient_groups]
    k = np.minimum(knearest, n_group)
    width = np.minimum(2 * k, n_group)
    start = group_start[recipient_groups] + np.clip(position - k, 0, n_group - width)
    offsets = np.arange(2 * knearest)[None, :]
    picks = rng.uniform(size=n_recipients)
    chosen = np.empty(n_recipients, dtype=np.int64)
    for lo in range(0, n_recipients, chunk_size):
        hi = min(lo + chunk_size, n_recipients)
        valid = offsets < width[lo:hi, None]
        candidates = np.where(valid, start[lo:hi, None] + offsets, 0)
        distance = np.where(
            valid,
            np.abs(sorted_values[candidates] - recipient_values[lo:hi, None]),
            np.inf,
        )
        nearest_first = np.argsort(distance, axis=1, kind="stable")
        pick = np.floor(picks[lo:hi] * k[lo:hi]).astype(np.int64)
        rows = np.arange(hi - lo)
        chosen[lo:hi] = candidates[rows, nearest_first[rows, pick]]
    return order[chosen], k


def match_nearest_brute(
    donor_values: np.ndarray,
    recipient_values: np.ndarray,
    knearest: int,
    rng: np.random.Generator,
    donor_groups: np.ndarray | None = None,
    recipient_groups: np.ndarray | None = None,
    max_cells: int = 5_000_000,
) -> np.ndarray:
    """
    The same draw as match_nearest - one donor at random from the k nearest
    in the recipient's group, k capped at the group's donor count - but on
    a match value of any dimension (rows of a 2-D array, Euclidean
    distance), by brute force. Meant for a few recipients (e.g. the leaf
    matching fallback); cost is recipients x donors in their group. Exact
    ties are broken at random.

    Returns the donor row index for each recipient. Raises ValueError if
    any recipient's group has no donors.
    """
    donor_values = np.asarray(donor_values, dtype=float)
    recipient_values = np.asarray(recipient_values, dtype=float)
    if donor_values.ndim == 1:
        donor_values = donor_values[:, None]
    if recipient_values.ndim == 1:
        recipient_values = recipient_values[:, None]
    n_recipients = recipient_values.shape[0]
    if donor_groups is None:
        donor_groups = np.zeros(donor_values.shape[0], dtype=np.int64)
        recipient_groups = np.zeros(n_recipients, dtype=np.int64)

    chosen = np.empty(n_recipients, dtype=np.int64)
    for g in np.unique(recipient_groups):
        recipients_g = np.flatnonzero(recipient_groups == g)
        donors_g = np.flatnonzero(donor_groups == g)
        if len(donors_g) == 0:
            raise ValueError("recipients in a group with no donors")
        k = min(knearest, len(donors_g))
        chunk = max(1, max_cells // len(donors_g))
        for lo in range(0, len(recipients_g), chunk):
            rows = recipients_g[lo : lo + chunk]
            distance = (
                (recipient_values[rows, None, :] - donor_values[None, donors_g, :]) ** 2
            ).sum(axis=2)
            #   Nearest first, random among exact ties
            order = np.lexsort((rng.uniform(size=distance.shape), distance), axis=-1)
            pick = rng.integers(0, k, size=len(rows))
            chosen[rows] = donors_g[order[np.arange(len(rows)), pick]]
    return chosen
