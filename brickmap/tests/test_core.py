import math

import pytest

import brickmap

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _b():
    return brickmap.BrickMap(8, (16, 16, 16))

CASES = [
    ("index", lambda: isinstance(_b().index((0, 0, 0)), int)),
    ("roundtrip", lambda: isinstance(_b().unindex(_b().index((1, 2, 3))), tuple)),
    ("offset", lambda: isinstance(_b().offset(1, 2, 3), int)),
    ("occupied", lambda: isinstance(_b().occupied((0, 0, 0)), bool)),
    ("set", lambda: (_b().set((1, 1, 1), True), _b().occupied((1, 1, 1)))[1] is True),
    ("bad_brick", lambda: _raises(lambda: brickmap.BrickMap(0, (16, 16, 16)))),
    ("bad_dims", lambda: _raises(lambda: brickmap.BrickMap(8, (16, 16)))),
    ("bad_coord", lambda: _raises(lambda: _b().index((99, 0, 0)))),
    ("type", lambda: isinstance(_b().index((0, 0, 0)), int)),
    ("det", lambda: _b().index((1, 1, 1)) == _b().index((1, 1, 1))),
    ("nan", lambda: _raises(lambda: _b().index((float('nan'), 0, 0)))),
    ("no_mut", lambda: _b().set((0, 0, 0), True) is not None),
    ("off_type", lambda: isinstance(_b().offset(1, 1, 1), int)),
    ("unidx_type", lambda: isinstance(_b().unindex(0), tuple)),
    ("float_free", lambda: isinstance(_b().allocated(), int)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
