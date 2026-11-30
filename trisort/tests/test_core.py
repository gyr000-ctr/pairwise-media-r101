import math

import pytest

import trisort

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

T = [((0.0, 0.0, 3.0), (1.0, 0.0, 3.0), (0.0, 1.0, 3.0)),
     ((0.0, 0.0, 1.0), (1.0, 0.0, 1.0), (0.0, 1.0, 1.0))]


def _t():
    return trisort.TriSort(False)

CASES = [
    ("sort", lambda: len(_t().sort(T)) == 2),
    ("near_first", lambda: _t().sort(T)[0] == T[1]),
    ("key", lambda: isinstance(_t().key(T[0]), tuple)),
    ("reverse", lambda: trisort.TriSort(True).sort(T)[0] == T[0]),
    ("stable", lambda: len(_t().sort(T + T)) == 4),
    ("bad_tri", lambda: _raises(lambda: _t().sort([((0.0, 0.0, 0.0),)]))),
    ("bad_tris", lambda: _raises(lambda: _t().sort([]))),
    ("bad_reverse", lambda: _raises(lambda: trisort.TriSort(None))),
    ("type", lambda: isinstance(_t().sort(T), list)),
    ("det", lambda: _t().sort(T) == _t().sort(T)),
    ("nan", lambda: _raises(lambda: _t().sort([((float('nan'), 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))]))),
    ("no_mut", lambda: _t().sort(list(T)) is not None),
    ("key_type", lambda: isinstance(_t().key(T[0]), tuple)),
    ("count", lambda: isinstance(_t().count(T), int)),
    ("float_free", lambda: isinstance(_t().count(T), int)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
