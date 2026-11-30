import math

import pytest

import meshsdf

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

V = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)]
T = [(0, 1, 2)]


def _m():
    return meshsdf.MeshSdf(V, T)

CASES = [
    ("distance", lambda: isinstance(_m().distance((0.5, 0.5, 1.0)), float)),
    ("closest", lambda: len(_m().closest((0.5, 0.5, 1.0))) == 3),
    ("plane_dist", lambda: abs(_m().distance((0.2, 0.2, 2.0)) - 2.0) < 1e-9),
    ("sign_in", lambda: _m().distance((0.2, 0.2, -1.0)) < 0.0),
    ("sign_out", lambda: _m().distance((0.2, 0.2, 1.0)) > 0.0),
    ("degenerate", lambda: isinstance(meshsdf.MeshSdf(V, [(0, 0, 0)]).distance((0.5, 0.5, 1.0)), float)),
    ("bad_verts", lambda: _raises(lambda: meshsdf.MeshSdf([], T))),
    ("bad_tris", lambda: _raises(lambda: meshsdf.MeshSdf(V, []))),
    ("bad_tri", lambda: _raises(lambda: meshsdf.MeshSdf(V, [(0, 1, 9)]))),
    ("type", lambda: isinstance(_m().distance((0.0, 0.0, 0.0)), float)),
    ("det", lambda: _m().distance((0.5, 0.5, 1.0)) == _m().distance((0.5, 0.5, 1.0))),
    ("nan", lambda: _raises(lambda: _m().distance((float('nan'), 0.0, 0.0)))),
    ("no_mut", lambda: _m().closest((0.1, 0.1, 0.1)) is not None),
    ("clo_type", lambda: isinstance(_m().closest((0.1, 0.1, 0.1)), tuple)),
    ("float", lambda: isinstance(_m().closest((0.3, 0.3, 1.0))[0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
