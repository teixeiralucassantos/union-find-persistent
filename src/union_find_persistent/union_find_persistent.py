"""A partially persistent union-find - built from scratch -
where every `union` call advances to a new version, but any past
version can still be queried for `connected`/`find` exactly as it
was at the time.

This is **partial** persistence, not full persistence (the kind
this corpus's own `persistent-segment-tree` demonstrates): only
the *latest* version can ever be extended with a new `union` -
there is no branching a new timeline off an older version. That
restriction is what makes the "fat node" technique below both
correct and simple: each index keeps a single, version-sorted
history of parent/rank values rather than a tree of them.

## Why no path compression

Ordinary union-find relies on **path compression** (flattening a
chain during `find`) to stay fast. But compression mutates nodes
purely as a side effect of a *query* - which makes no sense here,
since a query must never change what an earlier version looked
like. This structure drops compression entirely and relies solely
on **union by rank** (always attaching the shorter tree under the
taller one) to bound every find chain at O(log n), which is enough
to keep `find` and `connected` at O(log n) without compression.

## The fat-node technique

Each index `i` keeps `_parent_history[i]`, a list of
`(version_created, parent_value)` pairs sorted by version - a new
entry is appended only when `i`'s parent actually changes, which
`union` does for at most two indices per call (the two roots
involved). `_rank_history` works the same way for ranks. Looking
up index `i`'s parent *as of* some version is then a binary search
for the latest entry with `version_created <= version` - this is
the same principle this corpus's own structures use for persistent
versioning, specialized here to per-index fat nodes instead of a
tree of shared subtrees.
"""

from __future__ import annotations

from bisect import bisect_right

__all__ = ["PersistentUnionFind"]


class PersistentUnionFind:
    """A union-find over `n` elements (0-indexed) where every
    `union` advances to a new version, and any version - past or
    present - can be queried."""

    def __init__(self, n: int) -> None:
        self._n = n
        self._parent_history: list[list[tuple[int, int]]] = [[(0, i)] for i in range(n)]
        self._rank_history: list[list[tuple[int, int]]] = [[(0, 0)] for _ in range(n)]
        self._latest_version = 0

    @property
    def latest_version(self) -> int:
        return self._latest_version

    def _value_at(self, history: list[tuple[int, int]], version: int) -> int:
        index = bisect_right(history, (version, float("inf"))) - 1
        return history[index][1]

    def _parent_at(self, version: int, node: int) -> int:
        return self._value_at(self._parent_history[node], version)

    def _rank_at(self, version: int, node: int) -> int:
        return self._value_at(self._rank_history[node], version)

    def find(self, version: int, node: int) -> int:
        """Returns `node`'s set representative as of `version`."""
        self._validate_version(version)
        current = node
        while True:
            parent = self._parent_at(version, current)
            if parent == current:
                return current
            current = parent

    def connected(self, version: int, a: int, b: int) -> bool:
        """Returns whether `a` and `b` are in the same set as of
        `version`."""
        return self.find(version, a) == self.find(version, b)

    def union(self, a: int, b: int) -> int:
        """Unions the sets containing `a` and `b`, as of the
        latest version, and returns the resulting version (the
        same version as before if `a` and `b` were already in the
        same set)."""
        root_a = self.find(self._latest_version, a)
        root_b = self.find(self._latest_version, b)
        if root_a == root_b:
            return self._latest_version

        new_version = self._latest_version + 1
        rank_a = self._rank_at(self._latest_version, root_a)
        rank_b = self._rank_at(self._latest_version, root_b)

        if rank_a < rank_b:
            root_a, root_b = root_b, root_a
            rank_a, rank_b = rank_b, rank_a

        self._parent_history[root_b].append((new_version, root_a))
        if rank_a == rank_b:
            self._rank_history[root_a].append((new_version, rank_a + 1))

        self._latest_version = new_version
        return new_version

    def _validate_version(self, version: int) -> None:
        if not (0 <= version <= self._latest_version):
            raise IndexError(f"version {version} does not exist")
