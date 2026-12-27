from __future__ import annotations

import numpy as np


def leaf_cooccurrence_match(
    donor_leaves: np.ndarray,
    recipient_leaves: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    For each recipient row, pick a donor uniformly at random from the
    multiset of donors that share a leaf with it in ANY column (tree) of
    donor_leaves/recipient_leaves - donors sharing leaves across more
    trees are proportionally more likely to be picked, exactly like
    mice's mice.impute.rf: pool candidate donors from every tree's
    matching terminal node, then draw one uniformly from the pool.

    This never materializes that pool. It streams column-by-column
    (tree-by-tree) and maintains a running weighted reservoir sample of
    size 1 per recipient (Chao's algorithm, generalized to batched
    insertion - see the module docstring below for the derivation). Memory
    is O(n_recipients), independent of n_trees or how large the true
    candidate pools would be - nothing scales with total match count.

    Per tree t:
        1. Sort donor_leaves[:, t] (a groupby-via-sort) so every
           recipient's matching donors become one contiguous slice,
           found by two searchsorted calls (vectorized over all
           recipients at once).
        2. That slice ("batch") has some size k (0 if no match). If
           k > 0, replace the recipient's currently-held donor with a
           uniformly random member of the batch, with probability
           k / (count_so_far + k) - the standard weighted-reservoir
           replacement rule, applied to a batch instead of a single item.
        3. count_so_far += k.

    After all trees, current_donor holds one donor row index per
    recipient (or -1 if no donor ever shared a leaf with it in any tree).

    This makes no assumption about which library produced the leaf
    matrices, or how many trees there are - only that each column is some
    integer leaf/node id, comparable within that column. It is exactly as
    valid for RandomForest's one-leaf-per-tree columns as for a boosting
    model's multiple leaf-columns per round (e.g. one per class, before
    a shared/vector-leaf tree structure is used) - see
    Parameters._categorical_enum_dtypes/RandomForest()/XGBoost()/
    CatBoost() for the analogous "framework stays agnostic, each model
    owns its own quirks" pattern used elsewhere for tabular-ML imputation.

    Parameters
    ----------
    donor_leaves : np.ndarray
        Shape (n_donors, n_trees) - donor_leaves[i, t] is donor i's leaf/
        node id in tree t. Any integer dtype.
    recipient_leaves : np.ndarray
        Shape (n_recipients, n_trees) - same leaf/node id space as
        donor_leaves (i.e. produced by the same fitted model), for the
        rows needing a donor.
    rng : np.random.Generator
        Source of randomness - pass survey_kit.utilities.random's own
        RandomNumberGenerator() for the usual seeded-reproducibility
        convention used elsewhere in this codebase.

    Returns
    -------
    np.ndarray
        Shape (n_recipients,) int64 - for each recipient, the row index
        into donor_leaves of the donor selected for it, or -1 if that
        recipient shared no leaf with any donor in any tree (an
        essentially-degenerate case for a real forest/booster with a
        reasonable donor pool, but possible with pathologically small
        leaves or a tiny donor pool - callers should check for -1 rather
        than assume every recipient gets matched).
    """
    n_donors, n_trees = donor_leaves.shape
    n_recipients, n_trees_recipient = recipient_leaves.shape
    if n_trees != n_trees_recipient:
        raise ValueError(
            f"donor_leaves has {n_trees} tree columns but recipient_leaves "
            f"has {n_trees_recipient} - both must come from the same "
            f"fitted model's leaf-index output."
        )

    current_donor = np.full(n_recipients, -1, dtype=np.int64)
    count_so_far = np.zeros(n_recipients, dtype=np.int64)

    if n_donors == 0:
        return current_donor

    for t in range(n_trees):
        donor_col = donor_leaves[:, t]
        #   argsort, not a dict/groupby - a sorted array plus two
        #       searchsorted calls below finds every recipient's matching
        #       donor slice in one vectorized pass, without ever
        #       building a hash table or a (recipient, donor) pair list.
        order = np.argsort(donor_col, kind="stable")
        sorted_vals = donor_col[order]

        recip_col = recipient_leaves[:, t]
        lo = np.searchsorted(sorted_vals, recip_col, side="left")
        hi = np.searchsorted(sorted_vals, recip_col, side="right")
        bucket_size = hi - lo

        has_match = bucket_size > 0
        if not np.any(has_match):
            continue

        new_count = count_so_far + bucket_size

        #   A uniformly random representative from THIS tree's matching
        #       slice, for every recipient (computed for all recipients,
        #       not just matched ones - np.where below discards it for
        #       recipients with no match this tree, but np.where always
        #       evaluates both branches, so the indexing has to stay in
        #       bounds for everyone).
        offsets = np.zeros(n_recipients, dtype=np.int64)
        offsets[has_match] = np.minimum(
            (rng.random(int(has_match.sum())) * bucket_size[has_match]).astype(np.int64),
            bucket_size[has_match] - 1,
        )
        candidate_sorted_pos = np.clip(lo + offsets, 0, n_donors - 1)
        candidate_donor_idx = np.where(
            has_match, order[candidate_sorted_pos], -1
        )

        #   Weighted-reservoir replacement: this tree's batch (size k)
        #       replaces the running pick with probability
        #       k / (count_so_far + k) - see the module docstring's
        #       derivation. count_so_far == 0 (first-ever match) always
        #       replaces, since k / (0 + k) == 1.
        replace_prob = np.zeros(n_recipients)
        replace_prob[has_match] = (
            bucket_size[has_match] / new_count[has_match]
        )
        do_replace = has_match & (rng.random(n_recipients) < replace_prob)

        current_donor[do_replace] = candidate_donor_idx[do_replace]
        count_so_far = new_count

    return current_donor


def draw_from_cells(
    donor_cells: np.ndarray,
    recipient_cells: np.ndarray,
    weight: np.ndarray,
    rng: np.random.Generator,
    donor_values: np.ndarray | None = None,
    avoid: np.ndarray | None = None,
) -> np.ndarray:
    """
    A weighted hot deck on integer cells: for each recipient, the position
    of a donor from its cell, drawn on its own with probability
    proportional to weight. -1 where the cell has no donor with a
    positive weight.

    With avoid, never a donor whose donor_values is the recipient's avoid
    (whole numbers, and -1 for nothing to avoid).
    """
    usable = np.flatnonzero(weight > 0)
    if avoid is not None:
        #   In order of cell, then value: what to avoid is one block of the cell
        usable = usable[np.argsort(donor_values[usable], kind="stable")]
    order = usable[np.argsort(donor_cells[usable], kind="stable")]
    sorted_cells = donor_cells[order]
    first = np.searchsorted(sorted_cells, recipient_cells, side="left")
    last = np.searchsorted(sorted_cells, recipient_cells, side="right") - 1

    drawn = np.full(len(recipient_cells), -1, dtype=np.int64)
    found = last >= first
    first, last = first[found], last[found]
    #   The cell's donors split [start[first], start[last + 1]) in
    #       proportion to their weights
    start = np.concatenate([[0.0], np.cumsum(weight[order], dtype=np.float64)])
    if avoid is not None:
        drawn[found] = _draw_avoiding(
            order, sorted_cells, donor_values[order], start, first, last, recipient_cells[found], avoid[found], rng
        )
        return drawn
    at = start[first] + rng.random(len(first)) * (start[last + 1] - start[first])
    #   (clip: rounding can put at on the edge of the next cell)
    drawn[found] = order[np.clip(np.searchsorted(start, at, side="right") - 1, first, last)]
    return drawn


def _draw_avoiding(order, cells, values, start, first, last, recipient_cells, avoid, rng) -> np.ndarray:
    """draw_from_cells() with avoid: a draw from the cell with one block of it cut out."""
    n_values = int(max(values.max(initial=0), avoid.max(initial=0))) + 2
    keys = cells.astype(np.int64) * n_values + values + 1
    wanted = recipient_cells.astype(np.int64) * n_values + avoid + 1
    block, block_end = np.searchsorted(keys, wanted, side="left"), np.searchsorted(keys, wanted, side="right")
    before = start[block] - start[first]
    total = before + start[last + 1] - start[block_end]
    #   (all of the block's cell: nothing left to draw)
    left = (block - first) + (last + 1 - block_end) > 0
    at = rng.random(len(first)) * total
    after = at >= before
    at = np.where(after, start[block_end] + at - before, start[first] + at)
    lowest, highest = np.where(after, block_end, first), np.where(after, last, block - 1)
    #   (rounding, when the block is at an end of the cell)
    wrong = lowest > highest
    lowest, highest = np.where(wrong, np.where(after, first, block_end), lowest), np.where(
        wrong, np.where(after, block - 1, last), highest
    )
    at = np.clip(np.searchsorted(start, at, side="right") - 1, lowest, highest)
    return np.where(left, order[np.clip(at, 0, len(order) - 1)], -1)


#   In a category hot deck's parameters: the column with the category that
#       each recipient can't be given (SRMI.add(same_as=), for the ones who changed)
AVOID = "___avoid___"


class RandomTreeHotDeck:
    """
    A hot deck where the cells are the leaves of a random forest: each
    recipient gets one tree, chosen at random, and a donor from its leaf in
    that tree, drawn in proportion to weight. With avoid, see
    draw_from_cells(). That is a draw from the
    forest's prediction, the average over the trees of the weighted
    distribution in the recipient's leaf.

    The trees are passed one at a time, in add_tree(), and aren't needed
    after that. With groups, a donor has to be in the recipient's group
    too, and the choice is among the trees where the leaf has one.

    donors is the position of each recipient's donor so far, -1 for none.
    """

    def __init__(
        self,
        weight: np.ndarray,
        n_recipients: int,
        rng: np.random.Generator,
        donor_groups: np.ndarray | None = None,
        recipient_groups: np.ndarray | None = None,
        donor_values: np.ndarray | None = None,
        avoid: np.ndarray | None = None,
    ):
        self.weight = weight
        self.donor_values = donor_values
        self.avoid = avoid
        self.rng = rng
        self.donor_groups = donor_groups
        self.recipient_groups = recipient_groups
        self.donors = np.full(n_recipients, -1, dtype=np.int64)
        self._n_trees = np.zeros(n_recipients, dtype=np.int64)

    def add_tree(self, donor_leaves: np.ndarray, recipient_leaves: np.ndarray):
        if self.donor_groups is not None:
            n_groups = int(max(self.donor_groups.max(), self.recipient_groups.max())) + 1
            donor_leaves = donor_leaves.astype(np.int64) * n_groups + self.donor_groups
            recipient_leaves = recipient_leaves.astype(np.int64) * n_groups + self.recipient_groups

        drawn = draw_from_cells(
            donor_leaves, recipient_leaves, self.weight, self.rng, self.donor_values, self.avoid
        )
        #   The k-th tree with a donor replaces the ones before it with
        #       probability 1/k, so in the end each is equally likely
        found = drawn != -1
        self._n_trees += found
        switch = found & (self.rng.random(len(drawn)) * self._n_trees < 1)
        self.donors[switch] = drawn[switch]


def has_leaves(model) -> bool:
    """Whether extract_leaf_indices() works for a model, fitted or not."""
    return hasattr(model, "apply") or hasattr(model, "calc_leaf_indexes")


def extract_leaf_indices(model: object, X: object) -> np.ndarray:
    """
    Per-tree leaf/node id for each row of X, shape (n_rows, n_trees) -
    the format leaf_cooccurrence_match needs. Different tree-ensemble
    libraries expose this under different method names, so this just
    tries each in turn:
      - .apply(X) - scikit-learn's RandomForestRegressor/
        RandomForestClassifier and xgboost's XGBRegressor/XGBClassifier
        (sklearn API) both use this name.
      - .calc_leaf_indexes(X) - CatBoostRegressor/CatBoostClassifier's
        own name for the same thing.

    Raises AttributeError (with a message naming what IS supported) for
    any estimator exposing neither - e.g. a plain LinearRegression,
    which has no tree structure to extract at all.
    """
    if hasattr(model, "apply"):
        leaves = model.apply(X)
    elif hasattr(model, "calc_leaf_indexes"):
        leaves = model.calc_leaf_indexes(X)
    else:
        message = (
            f"Leaf-based donor matching needs an estimator that exposes "
            f"per-tree leaf indices (.apply() - scikit-learn/XGBoost - or "
            f".calc_leaf_indexes() - CatBoost), but {type(model).__name__} "
            f"exposes neither."
        )
        raise AttributeError(message)

    return np.asarray(leaves).astype(np.int64)
