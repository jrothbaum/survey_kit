"""
Predictive mean matching: for each recipient, pick one donor at random from
the knearest donors closest on a single match value (the model's
prediction), optionally only among donors in the recipient's own donate_by
group. match_nearest_k does the same on several match values (pmm's
match_on), with a k-d tree.

On one number, instead of a k-d tree match_nearest sorts the donors and binary-searches each recipient's position: in one dimension a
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
    near_tie: float = 1e-9,
) -> tuple[np.ndarray, np.ndarray]:
    """
    For each recipient, a donor drawn at random from the k donors (in its
    group, if groups are given) closest on the match value, where k is
    knearest capped at the group's donor count. Ties are broken at random
    for each recipient - what mice does by adding a fresh tiny jitter to
    each recipient's distances: when the k-th nearest distance is shared
    by more donors than there are places left, any of them is equally
    likely, however many there are. Donor values within near_tie of each
    other (relative to the largest absolute match value) count as tied,
    so predictions that differ only by floating-point noise are too.

    Parameters
    ----------
    donor_values, recipient_values : np.ndarray
        The match value (1-D). Don't jitter it: ties are handled here, and
        a jitter drawn once and shared by all recipients - however tiny -
        ranks a block of tied donors the same way for every recipient
        (by their jitter), so they all draw from the same few.
    knearest : int
    rng : np.random.Generator
    donor_groups, recipient_groups : np.ndarray | None
        Integer group codes (see group_codes), or None for one group.
    chunk_size : int
        Recipients per chunk for the window step (bounds its memory).
    near_tie : float
        Donor values whose sorted neighbors are within near_tie x the
        largest absolute match value of each other form one tied run, by
        default 1e-9 (well above floating-point noise, well below any
        meaningful difference in predictions).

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
    sorted_groups = donor_groups[order]

    #   Runs of donors tied on (group, value) - contiguous once sorted.
    #       Neighbors within the near-tie tolerance join a run, and every
    #       donor in a run takes its first value, so runs are exact ties
    #       from here on.
    finite = np.abs(np.concatenate([donor_values, recipient_values]))
    finite = finite[np.isfinite(finite)]
    tolerance = near_tie * (float(finite.max()) if finite.size else 0.0)
    gap = np.diff(sorted_values)
    new_run = np.ones(len(sorted_values), dtype=bool)
    new_run[1:] = ~(gap <= tolerance) | (sorted_groups[1:] != sorted_groups[:-1])
    run_id = np.cumsum(new_run) - 1
    run_start = np.flatnonzero(new_run)
    run_size = np.diff(np.append(run_start, len(sorted_values)))
    sorted_values = sorted_values[run_start[run_id]]
    donor_values = np.empty_like(donor_values)
    donor_values[order] = sorted_values
    del sorted_groups, new_run, gap, finite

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
    #   Donors before recipients on exact ties - either is fine, the tied
    #       run is handled whole below
    merged = np.lexsort((1 - is_donor, all_values, all_groups))
    donors_before = np.cumsum(is_donor[merged]) - is_donor[merged]
    position = np.empty(len(merged), dtype=np.int64)
    position[merged] = donors_before
    position = position[len(donor_values) :] - group_start[recipient_groups]
    del all_values, all_groups, is_donor, merged, donors_before

    #   Window of up to 2k donors around that position, within the group -
    #       it holds the k nearest. Of those, the c strictly closer than the
    #       k-th nearest distance d_k are in; the k - c other places go to
    #       donors at exactly d_k, at random. Picking one of the k at random
    #       is then: with probability c/k one of the c, otherwise any donor
    #       at d_k (all of them, even beyond the window - at most two runs,
    #       at r - d_k and r + d_k). Done in chunks of recipients: the window
    #       arrays are (recipients x 2 * knearest), several hundred bytes per
    #       recipient all at once, so chunking keeps the peak fixed whatever
    #       the data size.
    n_group = n_in_group[recipient_groups]
    k = np.minimum(knearest, n_group)
    width = np.minimum(2 * k, n_group)
    start = group_start[recipient_groups] + np.clip(position - k, 0, n_group - width)
    offsets = np.arange(2 * knearest)[None, :]
    picks = rng.uniform(size=n_recipients)
    picks_tied = rng.uniform(size=n_recipients)
    chosen = np.empty(n_recipients, dtype=np.int64)
    for lo in range(0, n_recipients, chunk_size):
        hi = min(lo + chunk_size, n_recipients)
        rows = np.arange(hi - lo)
        k_chunk = k[lo:hi]
        valid = offsets < width[lo:hi, None]
        candidates = np.where(valid, start[lo:hi, None] + offsets, 0)
        distance = np.where(
            valid,
            np.abs(sorted_values[candidates] - recipient_values[lo:hi, None]),
            np.inf,
        )
        nearest_first = np.argsort(distance, axis=1, kind="stable")
        d_k = distance[rows, nearest_first[rows, k_chunk - 1]]
        n_closer = (distance < d_k[:, None]).sum(axis=1)

        #   The (one or two) runs at distance d_k
        tied_run = np.where(distance == d_k[:, None], run_id[candidates], -1)
        run_a = tied_run.max(axis=1)
        run_b = np.where(tied_run >= 0, tied_run, run_a[:, None]).min(axis=1)
        size_a = run_size[run_a]
        size_b = np.where(run_b != run_a, run_size[run_b], 0)
        j = np.floor(picks_tied[lo:hi] * (size_a + size_b)).astype(np.int64)
        pick_tied = np.where(
            j < size_a, run_start[run_a] + j, run_start[run_b] + j - size_a
        )

        slot = np.floor(picks[lo:hi] * k_chunk).astype(np.int64)
        pick_closer = candidates[rows, nearest_first[rows, np.minimum(slot, k_chunk - 1)]]
        chosen[lo:hi] = np.where(slot < n_closer, pick_closer, pick_tied)
    return order[chosen], k


def match_nearest_k(
    donor_values: np.ndarray,
    recipient_values: np.ndarray,
    knearest: int,
    rng: np.random.Generator,
    donor_groups: np.ndarray | None = None,
    recipient_groups: np.ndarray | None = None,
    chunk_size: int = 500_000,
    near_tie: float = 1e-9,
    workers: int = 1,
) -> np.ndarray:
    """
    The same draw as match_nearest, on several match values (the columns of
    2-D arrays): one donor at random from the k nearest in the recipient's
    group, k capped at the group's donor count.

    Distance is Euclidean, with each column divided by its standard
    deviation over the donors, so they count equally whatever their units.
    Donors with the same values (within near_tie standard deviations) are
    one point of the tree: they're equally likely, however many there are,
    and cost nothing extra to search. All groups share one tree, with the
    groups set far apart on an additional axis.

    Returns the donor row index for each recipient. Raises ValueError if
    any recipient's group has no donors.
    """
    from scipy.spatial import cKDTree

    donor_values = np.asarray(donor_values, dtype=float)
    recipient_values = np.asarray(recipient_values, dtype=float)
    n_recipients = len(recipient_values)
    if n_recipients == 0:
        return np.empty(0, dtype=np.int64)
    if len(donor_values) == 0:
        raise ValueError("recipients in a group with no donors")

    center = donor_values.mean(axis=0)
    scale = donor_values.std(axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    donors = np.round((donor_values - center) / scale / near_tie) * near_tie
    recipients = (recipient_values - center) / scale

    k = np.full(n_recipients, min(knearest, len(donors)))
    if donor_groups is not None:
        n_groups = int(max(donor_groups.max(), recipient_groups.max()) + 1)
        k = np.minimum(knearest, np.bincount(donor_groups, minlength=n_groups)[recipient_groups])
        if np.any(k == 0):
            raise ValueError("recipients in a group with no donors")
        #   Farther apart than any two points can be within a group
        both = np.concatenate([donors, recipients])
        apart = 2 * float(np.linalg.norm(np.ptp(both, axis=0))) + 1
        donors = np.column_stack([donors, donor_groups * apart])
        recipients = np.column_stack([recipients, recipient_groups * apart])

    #   Distinct points, and the donors at each: members[start : start + size]
    columns = [f"x{i}" for i in range(donors.shape[1])]
    df_points = (
        pl.DataFrame(donors, schema=columns)
        .with_row_index("row")
        .group_by(columns, maintain_order=True)
        .agg(pl.col("row"))
    )
    members = df_points["row"].explode().to_numpy()
    size = df_points["row"].list.len().to_numpy().astype(np.int64)
    start = np.cumsum(size) - size
    tree = cKDTree(df_points.select(columns).to_numpy())

    #   The k nearest donors are at the k nearest points or fewer. Pick one of
    #       k places, find the point it falls in counting outward, and take any
    #       donor there - so the last point's donors share the places left.
    n_points = min(knearest, len(size))
    places = np.floor(rng.uniform(size=n_recipients) * k).astype(np.int64)
    within = rng.uniform(size=n_recipients)
    chosen = np.empty(n_recipients, dtype=np.int64)
    for lo in range(0, n_recipients, chunk_size):
        hi = min(lo + chunk_size, n_recipients)
        _, points = tree.query(recipients[lo:hi], k=np.arange(1, n_points + 1), workers=workers)
        up_to = np.cumsum(size[points], axis=1)
        nth = (up_to <= places[lo:hi, None]).sum(axis=1)
        point = points[np.arange(hi - lo), nth]
        chosen[lo:hi] = members[start[point] + np.floor(within[lo:hi] * size[point]).astype(np.int64)]
    return chosen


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
