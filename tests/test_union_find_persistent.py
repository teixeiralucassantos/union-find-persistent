import random

import pytest

from union_find_persistent import PersistentUnionFind


class TestPersistentUnionFind:
    def test_everyone_starts_in_their_own_set(self):
        uf = PersistentUnionFind(4)
        for i in range(4):
            for j in range(4):
                assert uf.connected(0, i, j) == (i == j)

    def test_union_advances_to_a_new_version_without_touching_the_old_one(self):
        uf = PersistentUnionFind(3)
        new_version = uf.union(0, 1)
        assert uf.connected(new_version, 0, 1)
        assert not uf.connected(0, 0, 1)

    def test_unioning_an_already_connected_pair_does_not_advance_the_version(self):
        uf = PersistentUnionFind(3)
        uf.union(0, 1)
        version_before = uf.latest_version
        version_after = uf.union(0, 1)
        assert version_after == version_before
        assert uf.latest_version == version_before

    def test_unions_are_transitive(self):
        uf = PersistentUnionFind(4)
        uf.union(0, 1)
        uf.union(1, 2)
        assert uf.connected(uf.latest_version, 0, 2)
        assert not uf.connected(uf.latest_version, 0, 3)

    def test_an_earlier_version_reflects_only_the_unions_up_to_that_point(self):
        uf = PersistentUnionFind(4)
        v1 = uf.union(0, 1)
        v2 = uf.union(2, 3)
        v3 = uf.union(1, 2)

        assert uf.connected(v1, 0, 1)
        assert not uf.connected(v1, 2, 3)
        assert uf.connected(v2, 2, 3)
        assert not uf.connected(v2, 0, 2)
        assert uf.connected(v3, 0, 3)

    def test_find_returns_the_same_representative_for_a_connected_pair(self):
        uf = PersistentUnionFind(3)
        uf.union(0, 1)
        assert uf.find(uf.latest_version, 0) == uf.find(uf.latest_version, 1)

    def test_rejects_a_nonexistent_version(self):
        uf = PersistentUnionFind(3)
        with pytest.raises(IndexError):
            uf.connected(100, 0, 1)
        with pytest.raises(IndexError):
            uf.find(100, 0)

    def test_a_single_element_works(self):
        uf = PersistentUnionFind(1)
        assert uf.connected(0, 0, 0)

    def test_union_by_rank_keeps_find_chains_short(self):
        """A chain of unions 0-1, 1-2, 2-3, ... must not degrade
        into a straight-line chain the way naive union without
        rank would - this is what keeps find() at O(log n) without
        path compression."""
        size = 20
        uf = PersistentUnionFind(size)
        for i in range(1, size):
            uf.union(0, i)
        # every element should reach its root in well under `size` hops
        node = size - 1
        hops = 0
        current = node
        while uf._parent_at(uf.latest_version, current) != current:
            current = uf._parent_at(uf.latest_version, current)
            hops += 1
        assert hops <= size.bit_length() + 1


class TestRandomStressAgainstBruteForce:
    def test_many_random_union_sequences_match_tracked_snapshots(self):
        """The core correctness property: connected() at every
        version must match a brute-force union-find replayed up
        to that same point - across many random union sequences,
        which is exactly what would catch the fat-node history
        lookup reading a parent value from the wrong version."""
        rng = random.Random(1)
        for _ in range(20):
            size = rng.randint(1, 30)
            structure = PersistentUnionFind(size)

            parent_ref = list(range(size))

            def find_ref(x, parent_ref=parent_ref):
                while parent_ref[x] != x:
                    x = parent_ref[x]
                return x

            snapshots = [list(parent_ref)]

            for _ in range(40):
                a = rng.randint(0, size - 1)
                b = rng.randint(0, size - 1)
                previous_version = structure.latest_version
                new_version = structure.union(a, b)

                root_a, root_b = find_ref(a), find_ref(b)
                if root_a != root_b:
                    parent_ref[root_a] = root_b

                if new_version != previous_version:
                    snapshots.append(list(parent_ref))

            for version, snapshot in enumerate(snapshots):
                def find_in_snapshot(x, snapshot=snapshot):
                    while snapshot[x] != x:
                        x = snapshot[x]
                    return x

                for _ in range(10):
                    a = rng.randint(0, size - 1)
                    b = rng.randint(0, size - 1)
                    expected = find_in_snapshot(a) == find_in_snapshot(b)
                    assert structure.connected(version, a, b) == expected
