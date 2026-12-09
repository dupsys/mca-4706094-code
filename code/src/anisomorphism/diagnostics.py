"""The anisomorphism diagnostics of Appendix A (manuscriptUpdatedV2).

Definitions of Appendix A, plus the rank-aware anisotropy index added in
Revision R2.

Revision V2 (reviewer 3, comment 1). The anisotropy lower bound of the
submitted version,

    Delta_iso >= (1/4d) (AI(X) - AI(Z))^2 tr(Sigma_X + Sigma_Z),

is FALSE: with n = 8, d = 4, four nonconstant columns of a normalised order-8
Hadamard matrix as common left singular vectors and second-moment spectra
(1/4, 1/4, 1/4, 1/4) and (7/24, 7/24, 7/24, 1/8), Delta_iso = 1/48 while the
right-hand side is 1/32 (see tests/test_spectral_bound.py). It has been
removed and replaced by Proposition A1 (Hoffman-Wielandt), which holds for
every n and d:

    Delta_iso(X, Z) = ||X X^T - Z Z^T||_F^2 / n^2
                    = delta_spec^2 + 2 ( sum_i lam_i(S_X) lam_i(S_Z) - ||X^T Z||_F^2 / n^2 )
                   >= delta_spec^2 = sum_i ( lam_i(S_X) - lam_i(S_Z) )^2,

with S = M^T M / n (the 1/n second-moment matrix, equal to the covariance
when the columns are centred) and eigenvalues sorted in decreasing order and
zero-padded. Corollary A1 keeps a single term (the d-th eigenvalues):
Delta_iso >= (lam_min(S_X) - lam_min(S_Z))^2, which with equal traces t reads
t^2 (AI(X) - AI(Z))^2 / d^2.

All spectra in this module use the 1/n convention, so that the eigenvalues of
S_X are exactly the nonzero eigenvalues of X X^T / n.
"""
import numpy as np


from .gpu import gpu_svd, gpu_matmul, gpu_eig
from .utils import procrustes, precision_at_1


def second_moment_spectrum(M, length=None):
    """
    Eigenvalues of S = M^T M / n, sorted in decreasing order and zero-padded
    to `length` (default d = M.shape[1]).

    They are computed as s_i^2 / n from the singular values s_i of M, which
    are also the nonzero eigenvalues of M M^T / n; this is the identity the
    proof of Proposition A1 uses.
    """
    n, d = M.shape
    lam = np.sort(np.asarray(gpu_svd(M)[1], dtype=float) ** 2 / n)[::-1]
    L = d if length is None else length
    out = np.zeros(max(L, len(lam)))
    out[:len(lam)] = lam
    return out[:L] if L >= len(lam) else out


def spectral_distortion(M1, M2):
    """
    Definition A2 -- Spectral distortion:
      delta_spec = ( sum_i (lam_i(S_X) - lam_i(S_Z))^2 )^(1/2),
    eigenvalues of S = M^T M / n sorted in decreasing order, zero-padded.

    Revision V2: the submitted code compared the singular values of the data
    matrices, not the eigenvalues of the covariance stated in the paper; it
    now matches Appendix A, so that delta_spec^2 is the bound of Prop. A1.
    """
    L = max(M1.shape[1], M2.shape[1])
    a = second_moment_spectrum(M1, L)
    b = second_moment_spectrum(M2, L)
    return float(np.linalg.norm(a - b))


def anisotropy_index(M):
    """
    Definition A3 -- Anisotropy index:
      AI(X) = 1 - d * lam_min(S_X) / tr(S_X)   in [0, 1],   S_X = X^T X / n.

    AI = 0 -> isotropic (all eigenvalues equal); AI = 1 -> rank-deficient.
    AI is scale-invariant, so the 1/n convention does not change its value.
    It is identically 1 whenever n < d.
    """
    lam = second_moment_spectrum(M)
    d = M.shape[1]
    tr = float(np.sum(lam)) + 1e-12
    return float(1.0 - d * max(float(lam[-1]), 0.0) / tr)


def spectral_lower_bound(M1, M2):
    """
    Proposition A1 (Hoffman-Wielandt):  Delta_iso(X, Z) >= delta_spec^2.

    Holds for every n and d (no rank condition), and with equality whenever
    X X^T and Z Z^T share eigenvectors with eigenvalues in the same order
    (e.g. reviewer 3's Hadamard example). Rotations leave both sides
    unchanged, so it is a floor on the residual of every orthogonal map.
    """
    return spectral_distortion(M1, M2) ** 2


def isometry_gap_remainder(M1, M2):
    """
    Exact remainder of Proposition A1:
      Delta_iso - delta_spec^2 = 2 ( sum_i lam_i(S_X) lam_i(S_Z) - ||X^T Z||_F^2 / n^2 ) >= 0.

    It is the part of the gap that comes from the row-space eigenvectors of
    the two Gram matrices not being matched in order, as opposed to the two
    variance profiles differing.
    """
    n = M1.shape[0]
    L = max(M1.shape[1], M2.shape[1])
    a = second_moment_spectrum(M1, L)
    b = second_moment_spectrum(M2, L)
    cross = float(np.sum(gpu_matmul(M1.T, M2) ** 2)) / n ** 2
    return float(2.0 * (np.dot(a, b) - cross))


def anisotropy_lower_bound(M1, M2):
    """
    Corollary A1 -- anisotropy form of the spectral bound:
      Delta_iso >= (lam_min(S_X) - lam_min(S_Z))^2
                 = t^2 (AI(X) - AI(Z))^2 / d^2   if tr S_X = tr S_Z = t.
    (With unit-norm rows, t = 1.) Returns (bound, AI(X), AI(Z)).

    Revision V2: this REPLACES the submitted bound
    (1/4d)(AI(X) - AI(Z))^2 tr(S_X + S_Z), which is false (module docstring).
    Being one term of the sum in Prop. A1, it is never larger than
    spectral_lower_bound, and it is 0 whenever both spaces are rank-deficient.
    """
    if M1.shape[1] != M2.shape[1]:
        raise ValueError('the anisotropy form needs equal dimensions')
    a, b = second_moment_spectrum(M1), second_moment_spectrum(M2)
    bound = (max(float(a[-1]), 0.0) - max(float(b[-1]), 0.0)) ** 2
    return float(bound), anisotropy_index(M1), anisotropy_index(M2)


def spectral_effective_rank(M):
    """
    Definition 5 — Spectral effective rank (Roy & Vetterli, 2007):
      EffRank(Σ) = exp(H(p))    where H(p) = −∑ᵢ pᵢ log pᵢ   [spectral entropy]
      and pᵢ = λᵢ / tr(Σ)      [normalised eigenvalue distribution]


    Range: [1, d].
      EffRank = d  → perfectly isotropic.
      EffRank = 1  → rank-1 collapse.


    Ratio EffRank(X)/d is the fractional effective dimensionality — the fraction
    of the embedding space doing useful representational work.
    """
    sv = gpu_svd(M)[1]
    sv = sv[sv > 1e-10]
    p  = sv / sv.sum()
    H  = -float(np.sum(p * np.log(p + 1e-12)))
    return float(np.exp(H))


def isometry_gap(M1, M2, W_oracle):
    """
    Definition 1 — Isometry gap (approximated at oracle W*):
      Δ_iso = (1/n²) ∑ᵢⱼ (⟨xᵢ,xⱼ⟩ − ⟨Wyᵢ,Wyⱼ⟩)²
            = ‖Gram(X) − Gram(W*Y)‖²_F / n²


    Note: for W ∈ O(d), ⟨Wyᵢ,Wyⱼ⟩ = ⟨yᵢ,yⱼ⟩ exactly (rotations preserve
    inner products). So Δ_iso = ‖Gram(X) − Gram(Y)‖²_F / n².
    The oracle mapping W* achieves the minimum over O(d); the true infimum
    can only be smaller (but computing it exactly is NP-hard for large d).
    """
    GX   = gpu_matmul(M1, M1.T)
    GY   = gpu_matmul(M2, M2.T)   # rotation doesn't change Gram matrix
    diff = GX - GY
    n    = M1.shape[0]
    return float(np.sum(diff**2) / n**2)


def truncated_gromov_hausdorff(M1, M2, W_oracle, k=5):
    """
    Definition 4 — Truncated Gromov-Hausdorff distance:
      d_GH^(k) = fraction of pairs (i,j) where k-NN membership differs
                 between the two spaces after oracle alignment.


    A value of 0 means the two spaces are topologically homeomorphic (same
    neighbourhood structure). A value of 1 means completely incompatible
    topological structure — no continuous bijection can map one space to the other.


    This is distinct from Δ_iso: Δ_iso measures metric (distance) incompatibility;
    d_GH measures topological (neighbourhood ordering) incompatibility.
    Both are needed to fully characterise anisomorphism.
    """
    M2r = gpu_matmul(M2, W_oracle.T)
    def knn_mat(A, k):
        sim = gpu_matmul(A, A.T)
        np.fill_diagonal(sim, -np.inf)
        idx = np.argsort(sim, axis=1)[:, -k:]
        mat = np.zeros(sim.shape, dtype=bool)
        for i, row in enumerate(idx):
            mat[i, row] = True
        return mat
    KX = knn_mat(M1, k)
    KY = knn_mat(M2r, k)
    return float(np.logical_xor(KX, KY).sum() / M1.shape[0]**2)


def spectral_effective_rank_cov(M):
    """
    Effective rank of the COVARIANCE spectrum:
      p_i = lambda_i / tr(Sigma),   lambda_i = s_i^2 / (N-1),
      ER  = exp(H(p)).


    Definition 5 of the paper is stated over the eigenvalues of Sigma, whereas
    spectral_effective_rank() above forms the entropy over the singular values
    of M. Both are reported; this one matches the written definition and is the
    one used by the SCM.
    """
    s = gpu_svd(M)[1]
    lam = (s ** 2) / max(M.shape[0] - 1, 1)
    lam = lam[lam > 1e-12]
    p = lam / lam.sum()
    return float(np.exp(-float(np.sum(p * np.log(p + 1e-300)))))


def anisotropy_index_eff(M):
    """
    Rank-aware anisotropy index:
      AI_eff(X) = 1 - ER(Sigma_X) / d   in [0, 1]


    AI_eff = 0  -> isotropic (ER = d);  AI_eff -> 1 -> directional collapse.


    Unlike 1 - d*lambda_min/tr(Sigma) this does not saturate at 1 when Sigma is
    rank-deficient (N < d), so |AI_eff(X) - AI_eff(Z)| is a non-degenerate
    exposure variable for the SCM.
    """
    return float(1.0 - spectral_effective_rank_cov(M) / M.shape[1])


def _run_diagnostic_published(Xd, Zd, W_oracle=None, lang='unknown', verbose=True):
    """
    Run the full anisomorphism diagnostic suite on a language pair.


    Parameters
    ----------
    Xd       : normalised source embedding matrix  (N × d)
    Zd       : normalised English embedding matrix  (N × d)
    W_oracle : oracle Procrustes mapping; computed internally if None
    lang     : language name string (for display)
    verbose  : if True, print the diagnostic report


    Returns
    -------
    dict of all five diagnostic metrics + the oracle P@1
    """
    if W_oracle is None:
        W_oracle = procrustes(Xd.T @ Zd)


    d_iso  = isometry_gap(Xd, Zd, W_oracle)
    d_spec = spectral_distortion(Xd, Zd)
    lb      = d_spec ** 2                      # Proposition A1
    lb_ani, ai_x, ai_z = anisotropy_lower_bound(Xd, Zd)   # Corollary A1
    er_x   = spectral_effective_rank(Xd)
    er_z   = spectral_effective_rank(Zd)
    d_gh   = truncated_gromov_hausdorff(Xd, Zd, W_oracle)
    d      = Xd.shape[1]
    oracle_p1 = precision_at_1(gpu_matmul(Xd, W_oracle), Zd)


    result = {
        'lang': lang, 'delta_iso': d_iso, 'delta_spec': d_spec,
        'lb': lb, 'lb_aniso': lb_ani,
        'delta_iso_remainder': d_iso - lb, 'ai_src': ai_x, 'ai_en': ai_z,
        'ai_gap': abs(ai_x - ai_z), 'er_src': er_x, 'er_en': er_z,
        'er_ratio': er_x / max(er_z, 1e-6), 'd_gh': d_gh,
        'oracle_p1': oracle_p1, 'd': d,
    }
    
    if verbose:
        print(f'  ┌─ Anisomorphism Diagnostic: {lang.upper():>10} vs English ─')
        print(f'  │  Δ_iso  (isometry gap)       : {d_iso:.6f}')
        print(f'  │  δ_spec² bound (Prop. A1)     : {lb:.6f}   [bound holds: {lb <= d_iso + 1e-9}]')
        print(f'  │  λ_min bound (Cor. A1)        : {lb_ani:.3e}')
        print(f'  │  δ_spec (spectral distortion) : {d_spec:.4f}')
        print(f'  │  AI(src) anisotropy           : {ai_x:.4f}   AI(en): {ai_z:.4f}   |ΔAI|={abs(ai_x-ai_z):.4f}')
        print(f'  │  EffRank src / en             : {er_x:.1f} / {er_z:.1f}   ratio={er_x/max(er_z,1e-6):.2f}')
        print(f'  │  d_GH^5 (topological mismatch): {d_gh:.4f}')
        print(f'  │  Oracle Procrustes P@1        : {oracle_p1:.3f}')
        print(f'  └──────────────────────────────────────────────────────')
    return result


def run_diagnostic(Xd, Zd, W_oracle=None, lang='unknown', verbose=False):
    """
    Full diagnostic suite: the published metrics plus the rank-aware anisotropy
    terms of Revision R2 (ai_src_eff, ai_en_eff, ai_gap_eff, er_cov_src,
    er_cov_en).

    Revision V2: 'lb' is now the spectral bound delta_spec^2 of Prop. A1 and
    'lb_aniso' its anisotropy corollary; 'lb_eff', which plugged AI_eff into
    the false submitted bound, has been removed.
    """
    r = _run_diagnostic_published(Xd, Zd, W_oracle, lang=lang, verbose=verbose)
    ax, az = anisotropy_index_eff(Xd), anisotropy_index_eff(Zd)
    r['ai_src_eff'] = ax
    r['ai_en_eff'] = az
    r['ai_gap_eff'] = abs(ax - az)
    r['er_cov_src'] = spectral_effective_rank_cov(Xd)
    r['er_cov_en'] = spectral_effective_rank_cov(Zd)
    return r
