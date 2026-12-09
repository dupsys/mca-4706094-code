#!/usr/bin/env python3
"""Checks for anisomorphism.explain and make_embeddings_train.

Run from the bundle root:  python code/tests/test_explain.py
Uses the adage corpus (fast); exits non-zero on the first failure.
"""
import os, sys, warnings
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
import numpy as np
from anisomorphism import load_yoruba_adages
from anisomorphism.alignment import make_embeddings_train, split_indices
from anisomorphism.utils import csls
from anisomorphism import explain as ex

TOL = 1e-10
_ADAGES = os.path.join(HERE, '..', '..', 'data', 'yoruba_adages', 'Yoruba_adage.xlsx')
if not os.path.exists(_ADAGES):            # V2: CI without the proverb corpus skips these tests
    import pytest
    pytest.skip('proverb corpus not available', allow_module_level=True)
src, en = load_yoruba_adages(_ADAGES)
N = len(src)
tr, te = split_indices(N, seed=0)
E = make_embeddings_train(src, en, 'yoruba', tr)
X, Z = E['X'], E['Z']


def test_no_leakage():
    """Changing held-out sentences must not change any training-row vector."""
    src2 = list(src)
    for i in te:
        src2[i] = 'xyz ' + src2[i][::-1]
    E2 = make_embeddings_train(src2, en, 'yoruba', tr)
    assert np.allclose(E2['X'][tr], X[tr], atol=0, rtol=0)
    assert list(E2['vec_x'].get_feature_names_out()) == list(E['vec_x'].get_feature_names_out())


def test_procrustes_exact():
    W = ex.fit_procrustes(X, Z, tr)
    for q in te:
        for t in (q, int(tr[0])):
            phi, psi, s = ex.procrustes_attribution(X[q], Z[t], W)
            assert abs(phi.sum() - s) < TOL and abs(psi.sum() - s) < TOL
            assert abs(s - float((X[q] @ W) @ Z[t])) < TOL


def test_cca_exact():
    fit = ex.fit_cca_procrustes(E['X_raw'], E['Z_raw'], tr, n_comp=10)
    P, Q, W = fit['P'], fit['Q'], fit['W']
    for q in te:
        for t in (q, int(tr[0])):
            a = ex.cca_attribution(fit, E['X_raw'][q], E['Z_raw'][t])
            pipeline = float(P[q] @ W @ Q[t])
            assert abs(a['score'] - pipeline) < 1e-9, (a['score'], pipeline)
            assert abs(a['phi'].sum() + a['phi_bias'] - a['score']) < TOL
            assert abs(a['psi'].sum() + a['psi_bias'] - a['score']) < TOL


def test_ridge_cca_exact():
    """Ridge CCA: same projections as run_cca_tuned.fit_cca/project, and exact attributions."""
    sys.path.insert(0, os.path.join(HERE, '..', 'scripts'))
    from run_cca_tuned import fit_cca, project
    for k, lam, w in ((10, 0.3, 'corr'), (50, 1.0, 'plain')):
        fit = ex.fit_ridge_cca_procrustes(E['X_raw'], E['Z_raw'], tr, k, lam, w)
        P0, Q0 = project(E['X_raw'], E['Z_raw'], fit_cca(E['X_raw'][tr], E['Z_raw'][tr], k, lam), w)
        P1, Q1 = fit['cca'].transform(E['X_raw'], E['Z_raw'])
        assert np.allclose(P0, P1, atol=1e-12) and np.allclose(Q0, Q1, atol=1e-12)
        P, Q, W = fit['P'], fit['Q'], fit['W']
        for q in te:
            for t in (q, int(tr[0])):
                a = ex.cca_attribution(fit, E['X_raw'][q], E['Z_raw'][t])
                assert abs(a['score'] - float(P[q] @ W @ Q[t])) < 1e-9
                assert abs(a['phi'].sum() + a['phi_bias'] - a['score']) < TOL
                assert abs(a['psi'].sum() + a['psi_bias'] - a['score']) < TOL


def test_csls_margin():
    W = ex.fit_procrustes(X, Z, tr)
    S = (X @ W) @ Z.T
    C = csls(X @ W, Z)
    q, g, o = int(te[0]), int(te[0]), int(te[1])
    m = ex.csls_margin(S, q, g, o)
    assert abs(m['margin'] - (C[q, o] - C[q, g])) < TOL
    assert abs(m['lexical'] + m['hubness'] - m['margin']) < TOL


def test_linear_shap_matches_exact():
    """KernelSHAP-free check: shap's linear explainer with a zero baseline
    reproduces phi_a = x_a (W z)_a on the linear core."""
    import shap
    W = ex.fit_procrustes(X, Z, tr)
    q = int(te[0]); t = W @ Z[q]
    expl = shap.explainers.Linear((t, 0.0), np.zeros((1, X.shape[1])))
    sv = expl.shap_values(X[q:q + 1])[0]
    phi, _, _ = ex.procrustes_attribution(X[q], Z[q], W)
    assert np.allclose(sv, phi, atol=1e-12)


def test_categories():
    cases = {' ọm': 'diacritic', 'ɗan': 'diacritic', '19 ': 'digit', 'ab,': 'punctuation',
             ' ab': 'word_boundary', 'abc': 'word_internal', 'ሰላ': 'ethiopic'}
    for g, c in cases.items():
        assert ex.ngram_category(g) == c, (g, ex.ngram_category(g), c)


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn(); print('ok ', name)
    print('all tests passed')
