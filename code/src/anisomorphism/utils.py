"""Shared mathematical utilities (notebook Section 3, Revision R1).

normalise, procrustes, csls, precision_at_1, refine, cayley_step, pca_whiten
and sinkhorn are unchanged from the submitted version. normalise_ref,
p1_subset and wilson_ci were added in Revision R1 for held-out evaluation.
"""
import numpy as np

from .gpu import gpu_svd, gpu_matmul

# scikit-learn's CCA calls scipy.linalg.svd (LAPACK gesdd), which occasionally fails to
# converge on the near-singular 1000-feature TF-IDF blocks. Retry with the slower gesvd
# driver, which computes the same decomposition; results are unchanged where gesdd succeeds.
import scipy.linalg as _sla
import sklearn.cross_decomposition._pls as _pls
_svd_gesdd = _pls.svd


def _svd_with_fallback(a, *args, **kw):
    try:
        return _svd_gesdd(a, *args, **kw)
    except np.linalg.LinAlgError:
        kw['lapack_driver'] = 'gesvd'
        return _sla.svd(a, *args, **kw)


_pls.svd = _svd_with_fallback


def normalise(M):
    """
    ℓ₂-normalise rows then mean-centre (paper Eq. 1).

    Step 1: xᵢ ← xᵢ / (‖xᵢ‖₂ + ε)       [project to unit hypersphere]
    Step 2: xᵢ ← xᵢ − X̄                   [remove global directional bias]
    Step 3: xᵢ ← xᵢ / (‖xᵢ − X̄‖₂ + ε)   [renormalise]

    The double normalisation is important: it both places vectors on the
    unit sphere AND removes the mean direction that would otherwise dominate
    the first principal component and artificially inflate correlation.

    Robustness: zero-norm rows (all-zero TF-IDF vectors, e.g. from sentences
    with no vocabulary coverage after stop-word removal) would produce NaN
    after division; ε = 1e-10 prevents this. Non-finite entries are zeroed.
    """
    eps = 1e-10
    M = np.where(np.isfinite(M), M, 0.0)   # replace NaN/Inf before anything
    M = M / (np.linalg.norm(M, axis=1, keepdims=True) + eps)
    M = M - M.mean(axis=0)
    M = M / (np.linalg.norm(M, axis=1, keepdims=True) + eps)
    M = np.where(np.isfinite(M), M, 0.0)   # catch any residual NaN
    return M


def procrustes(M):
    """
    Orthogonal Procrustes solution (paper Eq. 3):
      W* = argmax_{W: W⊤W=I} tr(W⊤M) = U V⊤
    where M = U Σ V⊤ is the thin SVD.

    Proof of optimality: tr(W⊤M) = tr(W⊤ U Σ V⊤) = tr(V⊤W⊤U Σ).
    Let Q = V⊤W⊤U ∈ O(d). Then tr(QΣ) ≤ tr(Σ) with equality iff Q = I,
    i.e., W = UV⊤. Uses GPU-accelerated SVD when CUDA is available.

    Robustness: if M contains NaN/Inf (from degenerate mutual-NN subsets,
    zero-norm rows after normalisation, or ill-conditioned Sinkhorn matrices)
    we fall back to the identity. If scipy SVD fails to converge we retry with
    numpy.linalg.svd which uses a different LAPACK driver (DGESVD vs DGESDD).
    """
    # Guard: replace any non-finite entries with 0 before decomposition
    if not np.all(np.isfinite(M)):
        M = np.where(np.isfinite(M), M, 0.0)
    if M.shape[0] == 0 or M.shape[1] == 0:
        d = max(M.shape)
        return np.eye(d)
    try:
        U, _, Vt = gpu_svd(M)
    except Exception:
        # Fallback: numpy uses DGESVD (divide-and-conquer vs QR iteration)
        try:
            U, _, Vt = np.linalg.svd(M, full_matrices=False)
        except Exception:
            d = M.shape[0]
            return np.eye(d)
    return gpu_matmul(U, Vt)


def orth_error(W):
    """
    Frobenius orthogonality error: ‖W⊤W − I‖_F.
    Should be ≈ 10⁻¹⁴ for Cayley retraction; ≈ 3–6 for MUSE approximate retraction.
    """
    k = W.shape[0]
    return float(np.linalg.norm(W.T @ W - np.eye(k), 'fro'))


def csls(Xm, Z_, k=5):
    """
    Cross-domain Similarity Local Scaling (paper Eq. 2):
      CSLS(xᵢ, zⱼ) = 2·cos(xᵢ, zⱼ) − r_T(xᵢ) − r_S(zⱼ)

    r_T(xᵢ) = mean of xᵢ's k-nearest English neighbours' cosines.
    r_S(zⱼ) = mean of zⱼ's k-nearest source neighbours' cosines.

    Purpose: CSLS corrects for hubness by penalising source or target vectors
    that are close to many counterparts on average (hubs), thus making the
    retrieval distribution more uniform.
    """
    c  = gpu_matmul(Xm, Z_.T)
    rT = np.mean(np.sort(c,  axis=1)[:, -k:], axis=1, keepdims=True)
    rS = np.mean(np.sort(c,  axis=0)[-k:, :], axis=0, keepdims=True)
    return 2 * c - rT - rS


def ind_dict(Xm, Z_, N):
    """Hard nearest-neighbour dictionary matrix D ∈ {0,1}^{N×N}."""
    D = np.zeros((N, N))
    D[np.arange(N), np.argmax(csls(Xm, Z_), axis=1)] = 1
    return D


def precision_at_1(Xm, Z_):
    """P@1: fraction of source sentences whose top-1 CSLS neighbour is the gold target."""
    N = Xm.shape[0]
    return float(np.mean(np.argmax(csls(Xm, Z_), axis=1) == np.arange(N)))


def refine(W, X_, Z_, steps=20):
    """
    Mutual nearest-neighbour Procrustes refinement.
    Iteratively: (1) find mutual nearest neighbours, (2) re-solve Procrustes on them.
    This is the post-hoc refinement step shared by all rotation-based methods.

    Robustness fixes:
      • If the mutual-NN set `mut` is empty (can happen with degenerate alignment
        at the start of training), fall back to ALL pairs rather than an empty solve.
      • If |mut| < d (fewer mutual pairs than embedding dimension), the matrix
        X[mut]ᵀ Z[fwd[mut]] is rank-deficient and SVD may not converge.
        We add a small Tikhonov regularisation ε·I before decomposing.
      • If procrustes raises any exception, keep the current W unchanged.
    """
    N = X_.shape[0]
    d = X_.shape[1]
    eps_reg = 1e-8
    for _ in range(steps):
        try:
            Xw  = X_ @ W
            sim = csls(Xw, Z_)
            fwd = np.argmax(sim, axis=1)
            bwd = np.argmax(sim, axis=0)
            mut = [i for i in range(N) if bwd[fwd[i]] == i]
            if len(mut) < max(2, d // 10):   # too few pairs → use all
                mut = list(range(N))
            M = X_[mut].T @ Z_[fwd[mut]]
            # Tikhonov regularisation if matrix might be rank-deficient
            if len(mut) < d:
                M = M + eps_reg * np.eye(d)
            W_new = procrustes(M)
            if np.all(np.isfinite(W_new)):
                W = W_new
        except Exception:
            pass   # keep current W if anything goes wrong
    return W


def cayley_step(W, G, tau, d):
    """
    Exact Cayley retraction on the Stiefel manifold (paper Eq. 5–7):

      A = G W⊤ − W G⊤   ∈ Skew(d)        [skew-symmetric generator]
      Φ = (I − τ/2·A)⁻¹ (I + τ/2·A)     [Cayley transform: Φ ∈ O(d) exactly]
      W ← Φ W                              [retracted update]

    Guarantee: ‖W⊤W − I‖_F = machine_epsilon for ALL τ > 0 and A.
    Contrast: MUSE retraction W ← (1+β)W − β(WW⊤)W accumulates O(τ²) error.

    The key identity: for skew-symmetric A, Φ⊤Φ = I always holds because
    Φ = exp(A·τ) + O(τ²) and exp(A·τ) is orthogonal when A is skew-symmetric.

    Robustness: if G contains NaN/Inf (from a degenerate dictionary step),
    we skip the update and return W unchanged. If the linear solve fails
    (near-singular (I − τ/2·A)), we halve τ and retry up to 4 times.
    """
    if not np.all(np.isfinite(G)):
        return W                            # skip degenerate gradient
    A   = G @ W.T - W @ G.T
    I_d = np.eye(d)
    t   = tau
    for _ in range(4):                      # halving backtrack on singular solve
        try:
            W_new = np.linalg.solve((I_d - t/2 * A).T, (I_d + t/2 * A).T).T @ W
            if np.all(np.isfinite(W_new)):
                return W_new
        except np.linalg.LinAlgError:
            pass
        t /= 2                              # reduce step size and retry
    return W                               # all retries failed — keep current W


def pca_whiten(M, k=60):
    """
    PCA projection and whitening (paper Eq. 8):
      X̃ = (X − X̄) Vₖ diag(σₖ)⁻¹

    Projects M to its top-k principal directions and scales each to unit variance.
    Effect on anisomorphism (Theorem 2 of paper):
      After whitening, AI(X̃) = AI(Ỹ) = 0, so the anisotropy lower bound
      (1/4d)(AI(X)−AI(Y))²·tr(Σ_X+Σ_Y) collapses to 0.
    This does NOT eliminate Δ_iso entirely (the spectral mismatch δ_spec may remain),
    but it removes the contribution from directional collapse.
    """
    M  = np.where(np.isfinite(M), M, 0.0)   # sanitise before whitening
    Mc = M - M.mean(axis=0)
    _, s, Vt = gpu_svd(Mc)
    k = min(k, int((s > 1e-8).sum()))
    Vk = Vt[:k]
    result = (Mc @ Vk.T) / (s[:k] + 1e-8)
    result = np.where(np.isfinite(result), result, 0.0)  # catch residual NaN
    return result, Vk, s[:k]


def sinkhorn(C, n_iter=20, reg=0.5):
    """
    Sinkhorn–Knopp doubly stochastic normalisation (paper Eq. 10):
      K = exp(S/ε)  then alternate row/column normalisation.
    Produces a soft assignment dictionary that provides smoother gradients
    than the hard nearest-neighbour dictionary, stabilising early iterations.

    Robustness: C/reg can be large (causing exp overflow → Inf → NaN in K).
    We shift by the row maximum before exponentiating (log-sum-exp trick),
    which is numerically equivalent but avoids overflow entirely.
    """
    # Log-sum-exp stabilisation: subtract row max before exp
    C_stable = C - C.max(axis=1, keepdims=True)
    K = np.exp(C_stable / reg)
    K = np.where(np.isfinite(K), K, 0.0)   # zero out any residual Inf
    for _ in range(n_iter):
        row_sum = K.sum(axis=1, keepdims=True)
        K /= np.where(row_sum > 1e-10, row_sum, 1.0)
        col_sum = K.sum(axis=0, keepdims=True)
        K /= np.where(col_sum > 1e-10, col_sum, 1.0)
    return K


def normalise_ref(M, mu=None):
    """
    normalise() with an explicit centring reference.

    Identical to normalise() when mu is None. When mu is supplied (the column
    mean of the TRAINING rows) the held-out rows are centred on training
    statistics only, so no test-set information enters the projection.

    Returns
    -------
    (M_normalised, mu_used)
    """
    eps = 1e-10
    M = np.where(np.isfinite(M), M, 0.0)
    M = M / (np.linalg.norm(M, axis=1, keepdims=True) + eps)
    if mu is None:
        mu = M.mean(axis=0)
    M = M - mu
    M = M / (np.linalg.norm(M, axis=1, keepdims=True) + eps)
    return np.where(np.isfinite(M), M, 0.0), mu


def p1_subset(Xm, Z_, q):
    """
    P@1 restricted to query rows q, retrieving from the FULL target pool.

    The candidate pool stays at size N, so held-out P@1 is directly comparable
    with the in-sample protocol; scoring against a pool of only |q| targets
    would make the task artificially easier as the test fraction shrinks.
    """
    sim = csls(Xm, Z_)
    return float(np.mean(np.argmax(sim[q], axis=1) == q))


def wilson_ci(k, n, z=1.959963985):
    """Wilson score interval for k successes in n trials."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))
