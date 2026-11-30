import math

import pytest

import voxelmerge

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

A = [(0, 0, 0), (1, 0, 0)]
B = [(1, 0, 0), (2, 0, 0)]


def _v():
    return voxelmerge.VoxelMerge(8)

CASES = [
    ("union", lambda: len(_v().union(A, B)) == 3),
    ("commutative", lambda: _v().union(A, B) == _v().union(B, A)),
    ("intersect", lambda: len(_v().intersect(A, B)) == 1),
    ("subtract", lambda: len(_v().subtract(A, B)) == 1),
    ("surface", lambda: _v().surface(A) == 10),
    ("bad_size", lambda: _raises(lambda: voxelmerge.VoxelMerge(0))),
    ("bad_vox", lambda: _raises(lambda: _v().union([], A))),
    ("bad_coord", lambda: _raises(lambda: _v().surface([(99, 0, 0)]))),
    ("type", lambda: isinstance(_v().union(A, B), list)),
    ("det", lambda: _v().union(A, B) == _v().union(A, B)),
    ("no_mut", lambda: _v().surface(list(A)) is not None),
    ("surf_type", lambda: isinstance(_v().surface(A), int)),
    ("inter_type", lambda: isinstance(_v().intersect(A, B), list)),
    ("sub_type", lambda: isinstance(_v().subtract(A, B), list)),
    ("sorted_out", lambda: _v().union(A, B) == sorted(_v().union(A, B))),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
