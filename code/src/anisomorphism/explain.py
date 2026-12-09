"""Exact attributions for alignment-based retrieval (XAI plan, experiment E1).

Supervised Procrustes and CCA + Procrustes score a source sentence x against an
English sentence z by a cosine between vectors that are linear in the TF-IDF
features up to per-sentence scalars and a constant offset. The cosine therefore
splits exactly over input n-gram features:

  Procrustes   cos(xW, z) = sum_a phi_a,          phi_a = x_a (W z)_a
  CCA          cos(v_x W_c, v_z) = sum_a phi_a + phi_bias

where for CCA phi_bias carries the centring offset of the projected space,
which belongs to no single input feature. The CSLS margin between a distractor
z' and the gold target z splits as

  CSLS(x,z') - CSLS(x,z) = 2 [cos(x,z') - cos(x,z)] - [r_S(z') - r_S(z)],

whose first term decomposes as above and whose second (hubness) term does not.

Every function here reproduces the arithmetic of normalise_ref and of the
scikit-learn CCA transform exactly, so sum(phi) + phi_bias equals the score to
floating-point precision; tests/test_explain.py checks this.
"""
import unicodedata

import numpy as np
from sklearn.cross_decomposition import CCA

from .utils import normalise_ref, procrustes, csls

EPS = 1e-10                       # the epsilon used by normalise_ref


# ── Procrustes ───────────────────────────────────────────────────────────────

def fit_procrustes(X, Z, train_idx):
    """Orthogonal map fitted on the training pairs of the normalised spaces."""
    return procrustes(X[train_idx].T @ Z[train_idx])


def procrustes_attribution(x, z, W):
    """
    Exact split of cos(xW, z) for unit-norm x, z and orthogonal W.

    Returns (phi, psi, score): phi over source features, psi over English
    features; phi.sum() == psi.sum() == score.
    """
    phi = x * (W @ z)
    psi = (x @ W) * z
    return phi, psi, float(x @ W @ z)


# ── CCA + Procrustes ─────────────────────────────────────────────────────────

def fit_cca_procrustes(X_raw, Z_raw, train_idx, n_comp=10, max_iter=2000, tol=1e-6):
    """
    CCA fitted on the training rows, projections centred on the training mean
    of the projected rows (the leakage-free form of run_alignment_split), and a
    Procrustes rotation fitted on the training rows.
    """
    tr = np.asarray(train_idx)
    cca = CCA(n_components=n_comp, max_iter=max_iter, tol=tol).fit(X_raw[tr], Z_raw[tr])
    P, Q = cca.transform(X_raw, Z_raw)
    mu_p = _unit(P[tr]).mean(axis=0)
    mu_q = _unit(Q[tr]).mean(axis=0)
    Pn, _ = normalise_ref(P, mu_p)
    Qn, _ = normalise_ref(Q, mu_q)
    W = procrustes(Pn[tr].T @ Qn[tr])
    return {'cca': cca, 'mu_p': mu_p, 'mu_q': mu_q, 'W': W, 'P': Pn, 'Q': Qn}


def svd_safe(M):
    """numpy's SVD (LAPACK gesdd), falling back to the slower but more robust
    gesvd driver when gesdd fails to converge on an ill-conditioned matrix."""
    try:
        return np.linalg.svd(M)
    except np.linalg.LinAlgError:
        import scipy.linalg
        return scipy.linalg.svd(M, lapack_driver='gesvd')


class RidgeCCA:
    """
    Closed-form ridge CCA (as run_cca_tuned.fit_cca) exposing the attributes of
    a fitted scikit-learn CCA that the attribution code uses, so that
    transform(R) = ((R - _x_mean) / _x_std) @ x_rotations_. With weight 'corr'
    each canonical direction is scaled by its canonical correlation, which is
    folded into the rotations.
    """
    def __init__(self, k, lam, weight):
        self.k, self.lam, self.weight = k, lam, weight

    def fit(self, X, Z):
        mx, mz = X.mean(0), Z.mean(0)
        Xc, Zc = X - mx, Z - mz
        n, d = X.shape
        Cxx, Czz, Cxz = Xc.T @ Xc / n, Zc.T @ Zc / n, Xc.T @ Zc / n
        Cxx = Cxx + self.lam * np.trace(Cxx) / d * np.eye(d)
        Czz = Czz + self.lam * np.trace(Czz) / Czz.shape[0] * np.eye(Czz.shape[0])

        def inv_sqrt(C):
            w, V = np.linalg.eigh(C)
            return (V / np.sqrt(np.maximum(w, 1e-12))) @ V.T

        Wx, Wz = inv_sqrt(Cxx), inv_sqrt(Czz)
        U, s, Vt = svd_safe(Wx @ Cxz @ Wz)
        A, B, rho = Wx @ U[:, :self.k], Wz @ Vt.T[:, :self.k], s[:self.k]
        if self.weight == 'corr':
            A, B = A * rho, B * rho
        self._x_mean, self._y_mean = mx, mz
        self._x_std, self._y_std = np.ones(X.shape[1]), np.ones(Z.shape[1])
        self.x_rotations_, self.y_rotations_, self.rho_ = A, B, rho
        return self

    def transform(self, X, Z=None):
        P = (X - self._x_mean) / self._x_std @ self.x_rotations_
        if Z is None:
            return P
        return P, (Z - self._y_mean) / self._y_std @ self.y_rotations_


def fit_ridge_cca_procrustes(X_raw, Z_raw, train_idx, k, lam, weight):
    """fit_cca_procrustes with ridge CCA in place of scikit-learn's CCA."""
    tr = np.asarray(train_idx)
    cca = RidgeCCA(k, lam, weight).fit(X_raw[tr], Z_raw[tr])
    P, Q = cca.transform(X_raw, Z_raw)
    mu_p = _unit(P[tr]).mean(axis=0)
    mu_q = _unit(Q[tr]).mean(axis=0)
    Pn, _ = normalise_ref(P, mu_p)
    Qn, _ = normalise_ref(Q, mu_q)
    W = procrustes(Pn[tr].T @ Qn[tr])
    return {'cca': cca, 'mu_p': mu_p, 'mu_q': mu_q, 'W': W, 'P': Pn, 'Q': Qn}


def _unit(M):
    M = np.where(np.isfinite(M), M, 0.0)
    return M / (np.linalg.norm(M, axis=1, keepdims=True) + EPS)


def _side_contributions(r, mean, std, R, mu):
    """
    Contributions of each raw feature of one row r to its final CCA vector.

    final = (p/(|p|+eps) - mu) / (|p/(|p|+eps) - mu| + eps),  p = ((r-mean)/std) R
    Returns C (n_features x k) with final = C.sum(0) + bias, and bias (k,).
    """
    s = (r - mean) / std
    C = s[:, None] * R                       # row a: contribution of feature a to p
    p = C.sum(axis=0)
    a1 = np.linalg.norm(p) + EPS
    u = p / a1 - mu
    a2 = np.linalg.norm(u) + EPS
    return C / (a1 * a2), -mu / a2


def cca_attribution(fit, x_raw, z_raw):
    """
    Exact split of the CCA + Procrustes cosine for one (source, English) pair.

    Returns phi (source features), phi_bias, psi (English features), psi_bias
    and the score; phi.sum() + phi_bias == psi.sum() + psi_bias == score.
    """
    cca, W = fit['cca'], fit['W']
    Cx, bx = _side_contributions(x_raw, cca._x_mean, cca._x_std, cca.x_rotations_, fit['mu_p'])
    Cz, bz = _side_contributions(z_raw, cca._y_mean, cca._y_std, cca.y_rotations_, fit['mu_q'])
    vx = Cx.sum(0) + bx
    vz = Cz.sum(0) + bz
    t = W @ vz                                # (vx W) . vz = vx . (W vz)
    phi = Cx @ t
    psi = Cz @ (W.T @ vx)
    score = float(vx @ W @ vz)
    return {'phi': phi, 'phi_bias': float(bx @ t), 'psi': psi,
            'psi_bias': float(bz @ (W.T @ vx)), 'score': score}


# ── CSLS margin ──────────────────────────────────────────────────────────────

def csls_terms(S_cos, k=5):
    """r_T (per query row) and r_S (per target column) of utils.csls."""
    rT = np.mean(np.sort(S_cos, axis=1)[:, -k:], axis=1)
    rS = np.mean(np.sort(S_cos, axis=0)[-k:, :], axis=0)
    return rT, rS


def csls_margin(S_cos, q, gold, other, k=5, rS=None):
    """
    CSLS(q, other) - CSLS(q, gold) split into its lexical (cosine) part and its
    hubness part. A positive margin means `other` outranks the gold target.
    Pass rS from csls_terms when calling this in a loop: computing it sorts the
    whole similarity matrix.
    """
    if rS is None:
        _, rS = csls_terms(S_cos, k)
    lex = 2.0 * (S_cos[q, other] - S_cos[q, gold])
    hub = -(rS[other] - rS[gold])
    return {'margin': float(lex + hub), 'lexical': float(lex), 'hubness': float(hub)}


# ── n-gram categories (experiment E3) ────────────────────────────────────────

_SPECIAL = set('ɓɗƙƴƘƁƊŋɛɔ')                # letters with no Unicode decomposition


def ngram_category(g):
    """
    Coarse category of a char_wb n-gram (word n-grams for English fall through).
    Order matters: the first matching rule wins.
    """
    core = g.strip()
    if not core:
        return 'space'
    if any(ch.isdigit() for ch in core):
        return 'digit'
    if any(unicodedata.category(ch).startswith('P') for ch in core):
        return 'punctuation'
    if any(unicodedata.category(c) == 'Mn' for ch in core
           for c in unicodedata.normalize('NFD', ch)) or any(ch in _SPECIAL for ch in core):
        return 'diacritic'
    if any('ሀ' <= ch <= '᎟' for ch in core):
        if any('a' <= ch.lower() <= 'z' for ch in core):
            return 'mixed_script'
        return 'ethiopic'
    if g.startswith(' ') or g.endswith(' '):
        return 'word_boundary'
    return 'word_internal'


def present_mask(x_raw):
    """Features that occur in the sentence (non-zero TF-IDF)."""
    return np.asarray(x_raw) > 0
