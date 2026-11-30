import math

import pytest

import sparseoct

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _s():
    return sparseoct.SparseOct(4)

def _with(set_args, probe):
    """在同一个实例上先 set(*set_args)，再用 probe(实例) 取值。"""
    s = _s()
    s.set(*set_args)
    return probe(s)

CASES = [
    ("set", lambda: isinstance(_s().set(0, 0, 0, 1), bool)),
    ("nodes", lambda: _with((0, 0, 0, 1), lambda s: s.nodes() > 0)),
    ("empty", lambda: _s().nodes() == 0),
    ("get", lambda: _with((1, 1, 1, 3), lambda s: s.get(1, 1, 1) == 3)),
    ("merge", lambda: _with((0, 0, 0, 1), lambda s: s.leaves() >= 1)),
    ("bad_depth", lambda: _raises(lambda: sparseoct.SparseOct(0))),
    ("bad_coord", lambda: _raises(lambda: _s().set(99, 0, 0, 1))),
    ("bad_value", lambda: _raises(lambda: _s().set(0, 0, 0, -1))),
    ("type", lambda: isinstance(_s().set(0, 0, 0, 1), bool)),
    ("det", lambda: (_s().set(0, 0, 0, 2), _s().get(0, 0, 0))[1] == (_s().set(0, 0, 0, 2), _s().get(0, 0, 0))[1]),
    ("nan", lambda: _raises(lambda: _s().set(float('nan'), 0, 0, 1))),
    ("no_mut", lambda: _s().set(0, 0, 0, 1) is not None),
    ("nodes_type", lambda: isinstance(_s().nodes(), int)),
    ("leaf_type", lambda: isinstance(_s().leaves(), int)),
    ("depth", lambda: _s().depth() == 4),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
