#!/usr/bin/env python3
"""Fairness check for CCA on FLORES-200 (Reviewer 1 Concern 3, Reviewer 2 Concern 1).

--corpus original runs the same check on the Yoruba adage corpus.

run_heldout_paired.py fits scikit-learn CCA with a fixed 10 components and no
regularisation. With 1,607 training pairs that may handicap CCA against
supervised Procrustes, which uses all 200 dimensions. This script tunes CCA on
the training rows only and re-scores it on the same held-out rows.

Same embeddings, splits (seeds 0..K-1), test rows and scoring (p1_subset, CSLS,
full N-target pool) as run_alignment_split. CCA is solved in closed form with
ridge regularisation:
    Cxx + lam*I, Cyy + lam*I, whitened cross-covariance -> SVD,
with lam given relative to the mean eigenvalue of each covariance. The grid is
k (components) x lam x weighting (plain, or each canonical direction scaled by
its canonical correlation). Projections are then normalised and rotated by
Procrustes on training rows, as in the original CCA+Procrustes.

Selection: an inner 80/20 split of the training rows; the configuration with the
best inner-validation P@1 (retrieval among training rows only) is refitted on
all training rows and scored once on the test rows. No test row is used for the
choice. For reference only, the script also reports the best grid point chosen
on the test rows themselves, which is an optimistic upper bound for CCA.
"""
import argparse, json, os, sys, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import numpy as np
from scipy import stats
from anisomorphism import LANGS, load_flores200, load_original_corpora
from anisomorphism.alignment import make_embeddings
from anisomorphism.utils import normalise_ref, procrustes, csls, p1_subset

KS = [10, 25, 50, 100, 150, 200]
LAMS = [1e-3, 1e-2, 1e-1, 0.3, 1.0, 3.0, 10.0]
WEIGHTS = ['plain', 'corr']


def fit_cca(X, Z, k, lam):
    """Ridge CCA on rows X, Z. Returns (mx, mz, A, B, rho)."""
    mx, mz = X.mean(0), Z.mean(0)
    Xc, Zc = X - mx, Z - mz
    n, d = X.shape
    Cxx, Czz, Cxz = Xc.T @ Xc / n, Zc.T @ Zc / n, Xc.T @ Zc / n
    Cxx += lam * np.trace(Cxx) / d * np.eye(d)
    Czz += lam * np.trace(Czz) / d * np.eye(d)

    def inv_sqrt(C):
        w, V = np.linalg.eigh(C)
        return (V / np.sqrt(np.maximum(w, 1e-12))) @ V.T

    Wx, Wz = inv_sqrt(Cxx), inv_sqrt(Czz)
    U, s, Vt = np.linalg.svd(Wx @ Cxz @ Wz)
    return mx, mz, Wx @ U[:, :k], Wz @ Vt.T[:, :k], s[:k]


def project(X, Z, fit, weight):
    mx, mz, A, B, rho = fit
    P, Q = (X - mx) @ A, (Z - mz) @ B
    if weight == 'corr':
        P, Q = P * rho, Q * rho
    return P, Q


def cca_procrustes_p1(X, Z, fit_rows, rot_rows, query, pool, k, lam, weight):
    """Fit CCA on fit_rows, rotate on rot_rows, score query rows against pool."""
    fit = fit_cca(X[fit_rows], Z[fit_rows], k, lam)
    P, Q = project(X[pool], Z[pool], fit, weight)
    P, _ = normalise_ref(P); Q, _ = normalise_ref(Q)
    pos = {r: i for i, r in enumerate(pool)}
    rr = np.array([pos[r] for r in rot_rows]); qq = np.array([pos[r] for r in query])
    W = procrustes(P[rr].T @ Q[rr])
    return p1_subset(P @ W, Q, qq)


def corrected_t(v, n_train, n_test):
    K = len(v)
    m, s2 = float(np.mean(v)), float(np.var(v, ddof=1))
    se = np.sqrt((1.0 / K + n_test / n_train) * s2)
    t = stats.t.ppf(0.975, K - 1)
    p = float(2 * stats.t.sf(abs(m / se), K - 1)) if se > 0 else 1.0
    return m, [m - t * se, m + t * se], p


def run_split(X_raw, Z_raw, N, seed, test_frac=0.2):
    # identical split to run_alignment_split
    rng = np.random.default_rng(seed)
    perm = rng.permutation(N)
    n_te = max(2, int(round(test_frac * N)))
    te, tr = np.sort(perm[:n_te]), np.sort(perm[n_te:])
    allrows = np.arange(N)

    Xn, _ = normalise_ref(X_raw.copy()); Zn, _ = normalise_ref(Z_raw.copy())
    W_sup = procrustes(Xn[tr].T @ Zn[tr])
    p_proc = p1_subset(Xn @ W_sup, Zn, te)

    # inner split of the training rows for model selection
    irng = np.random.default_rng(seed + 1000)
    ip = irng.permutation(tr)
    n_iv = int(round(0.2 * len(tr)))
    iv, itr = np.sort(ip[:n_iv]), np.sort(ip[n_iv:])

    grid, val, test = [], [], []
    for k in KS:
        for lam in LAMS:
            for w in WEIGHTS:
                grid.append((k, lam, w))
                val.append(cca_procrustes_p1(X_raw, Z_raw, itr, itr, iv, tr, k, lam, w))
                test.append(cca_procrustes_p1(X_raw, Z_raw, tr, tr, te, allrows, k, lam, w))
    best = int(np.argmax(val))
    best_test = int(np.argmax(test))
    return {'seed': seed, 'n_train': len(tr), 'n_test': len(te),
            'p1_procrustes_test': p_proc,
            'p1_cca_tuned_test': test[best], 'chosen': list(grid[best]),
            'inner_val_p1': val[best],
            'p1_cca_testpicked': test[best_test], 'testpicked': list(grid[best_test]),
            'grid_test_p1': {f'{k}|{lam}|{w}': t for (k, lam, w), t in zip(grid, test)}}


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('-k', '--splits', type=int, default=15)
    ap.add_argument('-o', '--out', default='runs/flores_cca_tuned.json')
    ap.add_argument('--langs', nargs='*', default=LANGS)
    ap.add_argument('--corpus', choices=['flores', 'original'], default='flores',
                    help='flores: FLORES-200 dev+devtest; original: Yoruba adages + generated corpora')
    a = ap.parse_args()

    corpora = load_flores200('both') if a.corpus == 'flores' else load_original_corpora()
    out = {}
    for lang in a.langs:
        c = corpora[lang]
        X_raw, Z_raw, _, _, N = make_embeddings(c['src'], c['en'], lang)
        runs = [run_split(X_raw, Z_raw, N, s) for s in range(a.splits)]
        n_tr, n_te = runs[0]['n_train'], runs[0]['n_test']
        cca = np.array([r['p1_cca_tuned_test'] for r in runs])
        pro = np.array([r['p1_procrustes_test'] for r in runs])
        opt = np.array([r['p1_cca_testpicked'] for r in runs])
        agg = {'lang': lang, 'N': N, 'n_train': n_tr, 'n_test': n_te, 'K': a.splits,
               'grid': {'k': KS, 'lam': LAMS, 'weight': WEIGHTS}, 'per_split': runs}
        for name, v in (('cca_tuned', cca), ('procrustes', pro), ('cca_testpicked', opt)):
            m, ci, _ = corrected_t(v, n_tr, n_te)
            agg[f'p1_{name}_test'] = m
            agg[f'ci_mean_{name}'] = [max(0.0, ci[0]), ci[1]]
        md, dci, dp = corrected_t(cca - pro, n_tr, n_te)
        d = cca - pro
        agg['paired_cca_tuned_minus_procrustes'] = {
            'mean': md, 'ci': dci, 'p': dp, 'cca_ahead': int((d > 0).sum()),
            'tied': int((d == 0).sum()), 'procrustes_ahead': int((d < 0).sum())}
        out[lang] = agg
        ch = [tuple(r['chosen']) for r in runs]
        top = max(set(ch), key=ch.count)
        print(f'{lang:<9} CCA tuned {100*cca.mean():.1f}  test-picked {100*opt.mean():.1f}  '
              f'Proc {100*pro.mean():.1f}  diff {100*md:+.1f} [{100*dci[0]:+.1f}, {100*dci[1]:+.1f}] '
              f'p={dp:.3g}  ahead {agg["paired_cca_tuned_minus_procrustes"]["cca_ahead"]}/'
              f'{agg["paired_cca_tuned_minus_procrustes"]["tied"]}/'
              f'{agg["paired_cca_tuned_minus_procrustes"]["procrustes_ahead"]}  '
              f'most chosen k,lam,w={top} ({ch.count(top)}/{len(ch)})', flush=True)

    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    json.dump(out, open(a.out, 'w'), indent=2)
    print(f'wrote {a.out}')
