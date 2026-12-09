#!/usr/bin/env python3
"""Spectral lower bound on the isometry gap (Appendix A, manuscriptUpdatedV2).

For row matrices X, Z in R^{n x d} and S_X = X^T X / n, S_Z = Z^T Z / n,

    Delta_iso(X, Z) = ||X X^T - Z Z^T||_F^2 / n^2
                    = delta_spec^2 + R,                                  (Prop. A1)
    delta_spec^2    = sum_i (lam_i(S_X) - lam_i(S_Z))^2,
    R               = 2 (sum_i lam_i(S_X) lam_i(S_Z) - ||X^T Z||_F^2 / n^2) >= 0,
    Delta_iso      >= (lam_min(S_X) - lam_min(S_Z))^2                     (Cor. A1)

with eigenvalues sorted in decreasing order and zero-padded (Hoffman-Wielandt).
With unit-norm rows, tr S = 1 and the corollary reads (AI(X) - AI(Z))^2 / d^2.

The script
  1. reproduces reviewer 3's counterexample to the submitted bound (A1) and
     shows that Prop. A1 holds with equality on it;
  2. checks Prop. A1, the remainder identity and Cor. A1 on 2000 random
     pairs of spaces, including rank-deficient ones (n < d);
  3. evaluates the bounds on the FLORES-200 spaces of the paper (all N = 2009
     rows, descriptive) and on the proverb corpus;
  4. records the submitted bound for comparison, and shows on synthetic data
     that it is not scale-consistent.

The dimension is set by TFIDF_DIM (200 or 1000), as for the other scripts.

usage: TFIDF_DIM=1000 run_spectral_bound.py <out.json>
"""
import json, os, sys, warnings
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
import numpy as np
from scipy.linalg import hadamard


def diso(X, Z):
    n = len(X)
    return float(np.linalg.norm(X @ X.T - Z @ Z.T) ** 2 / n ** 2)


def spec(X, L=None):
    """Eigenvalues of X^T X / n, decreasing, zero-padded to L (default d)."""
    n, d = X.shape
    lam = np.linalg.svd(X, compute_uv=False) ** 2 / n
    out = np.zeros(max(L or d, len(lam)))
    out[:len(lam)] = np.sort(lam)[::-1]
    return out[:(L or d)]


def bounds(X, Z):
    d = X.shape[1]
    a, b = spec(X), spec(Z)
    lam_x, lam_z = max(a[-1], 0.0), max(b[-1], 0.0)
    ai = lambda lam, tr: 1 - d * lam / tr
    D = diso(X, Z)
    cross = float(np.linalg.norm(X.T @ Z) ** 2 / len(X) ** 2)
    return {'diso': D,
            'spectral_lb': float(np.sum((a - b) ** 2)),
            'remainder': float(2 * (np.dot(a, b) - cross)),
            'lmin_lb': float((lam_x - lam_z) ** 2),
            'tr_x': float(a.sum()), 'tr_z': float(b.sum()),
            'ai2_x': ai(lam_x, a.sum()), 'ai2_z': ai(lam_z, b.sum()),
            'cor_lb_ai2': float((ai(lam_x, a.sum()) - ai(lam_z, b.sum())) ** 2
                                * a.sum() * b.sum() / d ** 2)}


def old_bound(X, Z):
    """Bound (A1) of the submitted version -- FALSE, kept only for comparison.
    1/n convention, as in reviewer 3's counterexample."""
    def ai(M):
        S = M.T @ M / len(M); w = np.linalg.eigvalsh(S)
        return 1 - S.shape[0] * max(w.min(), 0) / np.trace(S), np.trace(S)
    ax, tx = ai(X); az, tz = ai(Z)
    return float((ax - az) ** 2 * (tx + tz) / (4 * X.shape[1]))


def reviewer3_counterexample():
    """n = 8, d = 4: four nonconstant columns of a normalised order-8 Hadamard
    matrix as common left singular vectors; spectra (1/4,1/4,1/4,1/4) and
    (7/24,7/24,7/24,1/8). Rows are centred and of unit norm."""
    n = 8
    U = hadamard(n)[:, 1:5] / np.sqrt(n)
    lx = np.full(4, 1 / 4); lz = np.array([7 / 24, 7 / 24, 7 / 24, 1 / 8])
    return U * np.sqrt(n * lx), U * np.sqrt(n * lz)


def check_counterexample():
    X, Z = reviewer3_counterexample()
    assert np.allclose(np.linalg.norm(X, axis=1), 1) and np.allclose(np.linalg.norm(Z, axis=1), 1)
    assert np.allclose(X.mean(0), 0) and np.allclose(Z.mean(0), 0)
    r = bounds(X, Z); r['old_lb'] = old_bound(X, Z)
    assert abs(r['diso'] - 1 / 48) < 1e-12 and abs(r['old_lb'] - 1 / 32) < 1e-12
    assert r['old_lb'] > r['diso']                       # submitted bound violated
    assert abs(r['spectral_lb'] - r['diso']) < 1e-12     # Prop. A1 tight
    return r


def check_random(trials=2000, seed=0):
    rng = np.random.default_rng(seed)
    worst_slack, worst_ident, n_rankdef = np.inf, 0.0, 0
    for t in range(trials):
        n, d = int(rng.integers(3, 120)), int(rng.integers(2, 150))
        X = rng.normal(size=(n, d)) * rng.uniform(0.05, 3, d)
        Z = rng.normal(size=(n, d)) * rng.uniform(0.05, 3, d)
        if t % 2:   # the paper's normalisation: centre, then unit rows
            X -= X.mean(0); Z -= Z.mean(0)
            X /= np.linalg.norm(X, axis=1, keepdims=True); Z /= np.linalg.norm(Z, axis=1, keepdims=True)
        n_rankdef += n < d
        r = bounds(X, Z)
        assert r['spectral_lb'] <= r['diso'] * (1 + 1e-9), (n, d)
        assert r['lmin_lb'] <= r['spectral_lb'] * (1 + 1e-9) + 1e-15
        assert r['remainder'] >= -1e-9 * r['diso']
        worst_slack = min(worst_slack, (r['diso'] - r['spectral_lb']) / r['diso'])
        worst_ident = max(worst_ident, abs(r['diso'] - r['spectral_lb'] - r['remainder']) / r['diso'])
    return {'trials': trials, 'rank_deficient': int(n_rankdef), 'bound_held': True,
            'min_relative_slack': float(worst_slack), 'max_identity_error': float(worst_ident)}


if __name__ == '__main__':
    out = {'flores': {}, 'checks': {}}

    out['checks']['reviewer3_counterexample'] = r = check_counterexample()
    print('R3 counterexample: Diso %.6f (1/48)  submitted RHS %.6f (1/32)  delta_spec^2 %.6f'
          % (r['diso'], r['old_lb'], r['spectral_lb']), flush=True)
    out['checks']['random'] = r = check_random()
    print('random: %(trials)d draws (%(rank_deficient)d with n < d), bound held; '
          'min relative slack %(min_relative_slack).3g, identity error %(max_identity_error).1e' % r, flush=True)

    from anisomorphism import LANGS, load_flores200, load_original_corpora
    from anisomorphism.alignment import make_embeddings, DIM
    from anisomorphism.utils import normalise_ref, pca_whiten
    out['d'] = DIM
    fl = load_flores200('both')
    spaces = {}
    for l in LANGS:
        Xr, Zr, _, _, _ = make_embeddings(fl[l]['src'], fl[l]['en'], l)
        spaces[('flores', l)] = (normalise_ref(Xr.copy())[0], normalise_ref(Zr.copy())[0])
    ad = load_original_corpora(os.path.join(HERE, '..', '..', 'data', 'yoruba_adages', 'Yoruba_adage.xlsx'))['yoruba']
    Xr, Zr, _, _, _ = make_embeddings(ad['src'], ad['en'], 'yoruba')
    spaces[('adage', 'raw')] = (normalise_ref(Xr.copy())[0], normalise_ref(Zr.copy())[0])
    Xw, _, _ = pca_whiten(Xr.copy(), k=30); Zw, _, _ = pca_whiten(Zr.copy(), k=30)
    spaces[('adage', 'pca30')] = (normalise_ref(Xw)[0], normalise_ref(Zw)[0])

    for (grp, name), (X, Z) in spaces.items():
        r = bounds(X, Z); r['old_lb'] = old_bound(X, Z)
        assert r['spectral_lb'] <= r['diso'] + 1e-12 and r['lmin_lb'] <= r['spectral_lb'] + 1e-15
        assert abs(r['diso'] - r['spectral_lb'] - r['remainder']) < 1e-9
        assert abs(r['tr_x'] - 1) < 1e-6 and abs(r['tr_z'] - 1) < 1e-6
        out.setdefault(grp, {})[name] = r
        print(f"{grp:<6} {name:<8} Diso {r['diso']:.4f}  delta_spec^2 {r['spectral_lb']:.4f} "
              f"({100*r['spectral_lb']/r['diso']:.1f}%)  remainder {r['remainder']:.4f}  "
              f"lmin LB {r['lmin_lb']:.1e}  submitted (false) {r['old_lb']:.1e}", flush=True)

    # the submitted bound is not even scale-consistent: Diso scales as c^4, it as c^2
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 20)) * np.linspace(0.1, 3, 20); Z = rng.normal(size=(500, 20))
    out['scale_counterexample'] = [{'c': c, 'diso': diso(c * X, c * Z), 'old_lb': old_bound(c * X, c * Z),
                                    'spectral_lb': bounds(c * X, c * Z)['spectral_lb']} for c in (1, 0.1, 0.01)]
    for r in out['scale_counterexample']:
        print('scale', r['c'], 'Diso %.3e  submitted %.3e (holds %s)  delta_spec^2 %.3e' %
              (r['diso'], r['old_lb'], r['diso'] >= r['old_lb'], r['spectral_lb']))
    json.dump(out, open(sys.argv[1], 'w'), indent=1)
    print('wrote', sys.argv[1])
