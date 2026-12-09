"""Checks for Appendix A (manuscriptUpdatedV2): the submitted anisotropy bound
is false, and Proposition A1 / Corollary A1 hold.

Run:  python -m pytest code/tests/test_spectral_bound.py
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'scripts'))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
import numpy as np

import run_spectral_bound as rsb


def test_reviewer3_counterexample_breaks_submitted_bound():
    r = rsb.check_counterexample()
    assert r['old_lb'] > r['diso']
    assert np.isclose(r['diso'], 1 / 48) and np.isclose(r['old_lb'], 1 / 32)


def test_prop_a1_tight_on_counterexample():
    r = rsb.check_counterexample()
    assert np.isclose(r['spectral_lb'], r['diso'])
    assert abs(r['remainder']) < 1e-12


def test_prop_a1_random_including_rank_deficient():
    r = rsb.check_random(trials=500, seed=1)
    assert r['bound_held'] and r['rank_deficient'] > 0
    assert r['max_identity_error'] < 1e-8


def test_bound_rotation_invariant():
    rng = np.random.default_rng(2)
    X, Z = rng.normal(size=(40, 15)), rng.normal(size=(40, 15))
    Q, _ = np.linalg.qr(rng.normal(size=(15, 15)))
    a, b = rsb.bounds(X, Z), rsb.bounds(X, Z @ Q.T)
    assert np.isclose(a['diso'], b['diso']) and np.isclose(a['spectral_lb'], b['spectral_lb'])


def test_package_diagnostics_match_script():
    from anisomorphism.diagnostics import (isometry_gap, spectral_lower_bound,
                                           isometry_gap_remainder, anisotropy_lower_bound)
    X, Z = rsb.reviewer3_counterexample()
    assert np.isclose(isometry_gap(X, Z, None), 1 / 48)
    assert np.isclose(spectral_lower_bound(X, Z), 1 / 48)
    assert abs(isometry_gap_remainder(X, Z)) < 1e-12
    lb, ax, az = anisotropy_lower_bound(X, Z)
    assert np.isclose(ax, 0) and np.isclose(az, 0.5)
    assert np.isclose(lb, (1 / 4 - 1 / 8) ** 2) and lb <= 1 / 48
    rng = np.random.default_rng(3)
    for n, d in [(30, 10), (10, 30)]:
        X, Z = rng.normal(size=(n, d)), rng.normal(size=(n, d))
        r = rsb.bounds(X, Z)
        assert np.isclose(spectral_lower_bound(X, Z), r['spectral_lb'])
        assert np.isclose(isometry_gap_remainder(X, Z), r['remainder'])
