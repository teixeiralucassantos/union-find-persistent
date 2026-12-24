# union-find-persistent

A partially persistent union-find - built entirely from scratch -
where every `union` advances to a new version, but any past
version can still be queried for `connected`/`find` exactly as it
was at the time.

## Decisions worth knowing

- **This is partial persistence, not full persistence** (the kind
  this corpus's own `persistent-segment-tree` demonstrates): only
  the *latest* version can ever be extended with a new `union` -
  there is no branching a new timeline off an older version. That
  restriction is what makes the fat-node technique below both
  correct and simple.
- **No path compression** - compression mutates nodes purely as a
  side effect of a *query*, which makes no sense when a query must
  never change what an earlier version looked like. Correctness
  relies solely on **union by rank** (always attaching the shorter
  tree under the taller one) to bound every find chain at
  O(log n).
- **The fat-node technique**: each index keeps a version-sorted
  history of `(version_created, parent_value)` pairs, with a new
  entry appended only when that index's parent actually changes -
  at most two indices per `union` call. Looking up an index's
  parent as of some version is a binary search for the latest
  entry at or before that version.
- **Unioning an already-connected pair does not create a new
  version** - `union` returns the unchanged latest version rather
  than recording a no-op.

## Usage

```python
from union_find_persistent import PersistentUnionFind

network = PersistentUnionFind(5)
v1 = network.union(0, 1)
v2 = network.union(2, 3)

network.connected(v1, 0, 1)   # True
network.connected(v1, 2, 3)   # False - that merge hadn't happened yet
network.connected(v2, 2, 3)   # True
```

## Tests

`pytest` (10 tests) plus an end-to-end demo: a network-broadcast-
domain-audit scenario answering historical connectivity, a
no-op-union-does-not-advance-the-version test, a union-by-rank
chain-length check (find chains stay short without path
compression), and 20 random trials (40 unions each) matched
against a tracked-snapshot reference replayed at every version.

- `test_many_random_union_sequences_match_tracked_snapshots` is
  the strongest available correctness check - confirming
  `connected` at every version matches a brute-force union-find
  replayed up to that same point, across many random union
  sequences, which is exactly what would catch the fat-node
  history lookup reading a parent value from the wrong version.

## Known limitations

- Only partial persistence: there is no way to branch a new
  timeline from an older version the way a fully persistent
  structure (path-copying over a tree of versions) would allow.
- `find` and `connected` are O(log n) via union by rank alone,
  without path compression - slower in practice than a mutable
  union-find that can compress paths freely.
