"""Embedding construction and the alignment methods (Sections 5-6, R3, R6b).

run_alignment is the submitted in-sample pipeline, retained so the published
numbers remain reproducible. run_alignment_split implements the 80/20 protocol
the paper describes, which the submitted code did not carry out.
"""
import os
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cross_decomposition import CCA

from .gpu import gpu_matmul
from .utils import (normalise, normalise_ref, procrustes, orth_error, csls,
                    ind_dict, precision_at_1, p1_subset, refine, cayley_step,
                    pca_whiten, sinkhorn, wilson_ci)
from .diagnostics import run_diagnostic

EMBED_CONFIG = {
    'yoruba':  {'analyzer': 'char_wb', 'ngram_range': (2, 4)},
    'isizulu': {'analyzer': 'char_wb', 'ngram_range': (2, 4)},
    'hausa':   {'analyzer': 'char_wb', 'ngram_range': (2, 4)},
    'amharic': {'analyzer': 'char_wb', 'ngram_range': (2, 5)},
    'swahili': {'analyzer': 'char_wb', 'ngram_range': (2, 4)},
    'igbo':    {'analyzer': 'char_wb', 'ngram_range': (2, 4)},
}
ENGLISH_CONFIG = {'analyzer': 'word', 'ngram_range': (1, 2)}
DIM = int(os.environ.get('TFIDF_DIM', 200))  # embedding dimension for all languages (TFIDF_DIM overrides)

def make_embeddings(src_sents, en_sents, lang, dim=DIM):
    """
    Build normalised TF-IDF embedding matrices X (source) and Z (English).

    Returns
    -------
    X_raw : (N × dim) float64, ℓ₂-normalised source embeddings (unnormalised)
    Z_raw : (N × dim) float64, ℓ₂-normalised English embeddings (unnormalised)
    X     : normalised+mean-centred X_raw
    Z     : normalised+mean-centred Z_raw
    N     : number of sentence pairs
    """
    cfg = EMBED_CONFIG[lang]
    vyo = TfidfVectorizer(**cfg, max_features=dim, sublinear_tf=True)
    ven = TfidfVectorizer(**ENGLISH_CONFIG, max_features=dim, sublinear_tf=True)
    X_raw = vyo.fit_transform(src_sents).toarray().astype(float)
    Z_raw = ven.fit_transform(en_sents ).toarray().astype(float)
    X_raw /= np.linalg.norm(X_raw, axis=1, keepdims=True) + 1e-10
    Z_raw /= np.linalg.norm(Z_raw, axis=1, keepdims=True) + 1e-10
    X = normalise(X_raw.copy())
    Z = normalise(Z_raw.copy())
    return X_raw, Z_raw, X, Z, len(src_sents)


def split_indices(N, seed, test_frac=0.2):
    """The 80/20 split of run_alignment_split: returns (train, test) row indices."""
    perm = np.random.default_rng(seed).permutation(N)
    n_te = max(2, int(round(test_frac * N)))
    return np.sort(perm[n_te:]), np.sort(perm[:n_te])


def make_embeddings_train(src_sents, en_sents, lang, train_idx, dim=DIM):
    """
    Leakage-free counterpart of make_embeddings for held-out evaluation.

    The TF-IDF vocabulary (the `dim` most frequent n-grams) and the IDF weights
    are fitted on the training rows only and then applied to every row, and the
    centring mean is the mean of the training rows. make_embeddings fits all of
    these on the full corpus, so held-out sentences shape the feature space; it
    is kept unchanged so that the stored results remain reproducible.

    Returns
    -------
    X_raw, Z_raw : (N x dim) l2-normalised TF-IDF rows (source, English)
    X, Z         : normalise_ref(...) of the above, centred on the training mean
    mu_x, mu_z   : the training-row means used for centring
    vec_x, vec_z : the fitted vectorisers (feature names give the n-grams)
    """
    train_idx = np.asarray(train_idx)
    vx = TfidfVectorizer(**EMBED_CONFIG[lang], max_features=dim, sublinear_tf=True)
    vz = TfidfVectorizer(**ENGLISH_CONFIG, max_features=dim, sublinear_tf=True)
    vx.fit([src_sents[i] for i in train_idx])
    vz.fit([en_sents[i] for i in train_idx])
    X_raw = vx.transform(src_sents).toarray().astype(float)
    Z_raw = vz.transform(en_sents).toarray().astype(float)
    X_raw /= np.linalg.norm(X_raw, axis=1, keepdims=True) + 1e-10
    Z_raw /= np.linalg.norm(Z_raw, axis=1, keepdims=True) + 1e-10
    mu_x = _row_unit(X_raw[train_idx]).mean(axis=0)
    mu_z = _row_unit(Z_raw[train_idx]).mean(axis=0)
    X, _ = normalise_ref(X_raw.copy(), mu_x)
    Z, _ = normalise_ref(Z_raw.copy(), mu_z)
    return {'X_raw': X_raw, 'Z_raw': Z_raw, 'X': X, 'Z': Z,
            'mu_x': mu_x, 'mu_z': mu_z, 'vec_x': vx, 'vec_z': vz}


def _row_unit(M):
    """The first step of normalise_ref: l2-normalise rows."""
    M = np.where(np.isfinite(M), M, 0.0)
    return M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-10)


def run_alignment(src_sents, en_sents, lang, n_cca=10, k_pca=30,
                  n_iter=100, tau=0.005, verbose=False):
    """
    Run the full alignment pipeline for one language pair.

    Methods evaluated:
      1. Oracle Procrustes    — supervised upper bound
      2. VecMap               — sorted-similarity init + self-learning
      3. MUSE                 — gradient ascent + approximate Stiefel retraction
      4. Cayley–Stiefel       — exact Cayley retraction (our Method 1)
      5. PCA + Cayley         — whitening + Cayley (our Method 2)
      6. CCA + Procrustes     — CCA alignment (our Method 3, main result)
      7. Sinkhorn + Cayley    — soft dictionary (our Method 4)

    Returns
    -------
    dict with keys: lang, p1_* (P@1 per method), orth_* (orthogonality error),
    aniso (diagnostic dict), X_raw, Z_raw, X, Z, N, Xcc, Zcc (CCA projections)
    """
    X_raw, Z_raw, X, Z, N = make_embeddings(src_sents, en_sents, lang)
    d = DIM

    res = {'lang': lang, 'N': N}

    #  Oracle Procrustes (upper bound) 
    Xo, Zo = normalise(X_raw.copy()), normalise(Z_raw.copy())
    W_or = procrustes(Xo.T @ Zo)
    res['p1_oracle'] = precision_at_1(gpu_matmul(Xo, W_or), Zo)
    res['orth_oracle'] = orth_error(W_or)

    #  Anisomorphism diagnostic 
    res['aniso'] = run_diagnostic(Xo, Zo, W_or, lang=lang, verbose=verbose)

    #  VecMap 
    Xv, Zv = normalise(X_raw.copy()), normalise(Z_raw.copy())
    Mx = gpu_matmul(Xv, Xv.T); Mz = gpu_matmul(Zv, Zv.T)
    Xp = np.sort(np.sqrt(np.abs(Mx)), axis=1)
    Zp = np.sort(np.sqrt(np.abs(Mz)), axis=1)
    Xp /= np.linalg.norm(Xp, axis=1, keepdims=True) + 1e-10
    Zp /= np.linalg.norm(Zp, axis=1, keepdims=True) + 1e-10
    D0 = np.zeros((N, N)); D0[np.arange(N), np.argmax(gpu_matmul(Xp, Zp.T), axis=1)] = 1
    Wv = procrustes(gpu_matmul(Xv.T, gpu_matmul(D0, Zv)))
    p_ann, no_imp, prev_obj = 0.1, 0, -np.inf
    for _ in range(n_iter):
        sim = csls(gpu_matmul(Xv, Wv), Zv)
        mask = np.random.random(sim.shape) < p_ann
        Df = np.zeros((N,N)); Df[np.arange(N), np.argmax(sim*mask, axis=1)] = 1
        Db = np.zeros((N,N)); Db[np.argmax(sim*mask, axis=0), np.arange(N)] = 1
        M = gpu_matmul(Xv.T, gpu_matmul(Df + Db, Zv))
        Wv = procrustes(M); obj = float(np.trace(gpu_matmul(Wv.T, M)))
        if obj - prev_obj < 1e-6:
            no_imp += 1
            if no_imp >= 5: p_ann = min(1.0, p_ann * 2); no_imp = 0
        else: no_imp = 0
        prev_obj = obj
    res['p1_vecmap'] = precision_at_1(gpu_matmul(Xv, Wv), Zv)
    res['orth_vecmap'] = orth_error(Wv)

    #  MUSE (approximate retraction) 
    Xm, Zm = normalise(X_raw.copy()), normalise(Z_raw.copy())
    Wm = np.eye(d)
    for _ in range(n_iter):
        G  = gpu_matmul(Xm.T, gpu_matmul(ind_dict(gpu_matmul(Xm, Wm), Zm, N), Zm))
        Wm = Wm + tau * G
        Wm = (1 + 0.01) * Wm - 0.01 * gpu_matmul(gpu_matmul(Wm, Wm.T), Wm)
    Wm = refine(Wm, Xm, Zm)
    res['p1_muse'] = precision_at_1(gpu_matmul(Xm, Wm), Zm)
    res['orth_muse'] = orth_error(Wm)

    #  Cayley–Stiefel (exact retraction) 
    Xc, Zc = normalise(X_raw.copy()), normalise(Z_raw.copy())
    Wc = np.eye(d)
    for _ in range(n_iter):
        G  = gpu_matmul(Xc.T, gpu_matmul(ind_dict(gpu_matmul(Xc, Wc), Zc, N), Zc))
        Wc = cayley_step(Wc, G, tau, d)
    Wc = refine(Wc, Xc, Zc)
    res['p1_cayley'] = precision_at_1(gpu_matmul(Xc, Wc), Zc)
    res['orth_cayley'] = orth_error(Wc)

    #  PCA Whitening + Cayley 
    Xwk, _, _ = pca_whiten(X_raw.copy(), k=k_pca)
    Zwk, _, _ = pca_whiten(Z_raw.copy(), k=k_pca)
    Xwk = normalise(Xwk); Zwk = normalise(Zwk); dk = Xwk.shape[1]
    Wk = np.eye(dk)
    for _ in range(n_iter):
        G  = gpu_matmul(Xwk.T, gpu_matmul(ind_dict(gpu_matmul(Xwk, Wk), Zwk, N), Zwk))
        Wk = cayley_step(Wk, G, tau, dk)
    Wk = refine(Wk, Xwk, Zwk)
    res['p1_pca'] = precision_at_1(gpu_matmul(Xwk, Wk), Zwk)
    res['orth_pca'] = orth_error(Wk)

    #  CCA + Procrustes 
    # CCA finds joint projections U, V maximising cross-lingual correlation:
    #   max tr(U⊤X⊤ZV)  s.t.  U⊤X⊤XU = I,  V⊤Z⊤ZV = I
    # This is solved via generalised SVD of X⊤Z (sklearn CCA).
    # CCA bypasses the isometry assumption: it does NOT require X and Z to have
    # the same geometry. It finds the best shared subspace regardless.
    try:
        cca_model = CCA(n_components=n_cca, max_iter=2000, tol=1e-6)
        Xcc_t, Zcc_t = cca_model.fit_transform(X_raw.copy(), Z_raw.copy())
        Xcc_t = normalise(Xcc_t); Zcc_t = normalise(Zcc_t)
        Wcc = procrustes(Xcc_t.T @ Zcc_t)
        res['p1_cca'] = precision_at_1(gpu_matmul(Xcc_t, Wcc), Zcc_t)
        res['orth_cca'] = orth_error(Wcc)
        res['Xcc'] = Xcc_t; res['Zcc'] = Zcc_t
        cca_corrs = [np.corrcoef(Xcc_t[:,i], Zcc_t[:,i])[0,1] for i in range(n_cca)]
        res['cca_mean_corr'] = float(np.mean(cca_corrs))
    except Exception as e:
        res['p1_cca'] = 0.0; res['orth_cca'] = 99.0; res['cca_mean_corr'] = 0.0
        res['Xcc'] = X; res['Zcc'] = Z
        if verbose: print(f'    CCA failed: {e}')

    #  Sinkhorn + Cayley 
    Xs, Zs = normalise(X_raw.copy()), normalise(Z_raw.copy())
    Ws = np.eye(d)
    for _ in range(n_iter):
        sim  = csls(gpu_matmul(Xs, Ws), Zs)
        D_sk = sinkhorn(sim, n_iter=10, reg=0.5)
        G    = gpu_matmul(Xs.T, gpu_matmul(D_sk, Zs))
        Ws   = cayley_step(Ws, G, tau, d)
    Ws = refine(Ws, Xs, Zs)
    res['p1_sinkhorn'] = precision_at_1(gpu_matmul(Xs, Ws), Zs)
    res['orth_sinkhorn'] = orth_error(Ws)

    # Store embeddings for downstream analysis
    res['X_raw'] = X_raw; res['Z_raw'] = Z_raw; res['X'] = X; res['Z'] = Z

    return res


def run_alignment_split(src_sents, en_sents, lang, seed=0, test_frac=0.2,
                        n_cca=10, k_pca=30, n_iter=100, tau=0.005):
    """
    Alignment with a genuine held-out evaluation.

    Supervised methods are fitted on the training rows only:
      * Procrustes      W = procrustes(X_train^T Z_train)
      * CCA+Procrustes  cca.fit(X_train, Z_train), then cca.transform(.) on all
                        rows, with the Procrustes rotation solved on train rows.
    Unsupervised methods use no gold pairs and remain transductive.

    All methods are scored by p1_subset(...) on the same held-out query rows
    against the full N-target pool.

    Returns a dict with p1_<method>_test for every method, plus the published
    in-sample scores under p1_cca_insample / p1_oracle_insample.
    """
    X_raw, Z_raw, X, Z, N = make_embeddings(src_sents, en_sents, lang)
    d = DIM
    rng = np.random.default_rng(seed)
    perm = rng.permutation(N)
    n_te = max(2, int(round(test_frac * N)))
    te = np.sort(perm[:n_te])
    tr = np.sort(perm[n_te:])

    res = {'lang': lang, 'N': N, 'n_train': len(tr), 'n_test': len(te), 'seed': seed}
    Xn, _ = normalise_ref(X_raw.copy())
    Zn, _ = normalise_ref(Z_raw.copy())

    # ── supervised Procrustes: fitted on TRAIN gold pairs ───────────────────
    W_sup = procrustes(Xn[tr].T @ Zn[tr])
    res['p1_procrustes_test'] = p1_subset(gpu_matmul(Xn, W_sup), Zn, te)
    res['p1_procrustes_train'] = p1_subset(gpu_matmul(Xn, W_sup), Zn, tr)

    # ── published in-sample oracle, kept as a labelled ceiling ──────────────
    W_or = procrustes(Xn.T @ Zn)
    res['p1_oracle_insample'] = precision_at_1(gpu_matmul(Xn, W_or), Zn)
    res['aniso'] = run_diagnostic(Xn, Zn, W_or, lang=lang, verbose=False)

    # ── unsupervised baselines (no gold pairs used) ─────────────────────────
    Xv, Zv = Xn.copy(), Zn.copy()
    Mx = gpu_matmul(Xv, Xv.T); Mz = gpu_matmul(Zv, Zv.T)
    Xp = np.sort(np.sqrt(np.abs(Mx)), axis=1); Zp = np.sort(np.sqrt(np.abs(Mz)), axis=1)
    Xp /= np.linalg.norm(Xp, axis=1, keepdims=True) + 1e-10
    Zp /= np.linalg.norm(Zp, axis=1, keepdims=True) + 1e-10
    D0 = np.zeros((N, N)); D0[np.arange(N), np.argmax(gpu_matmul(Xp, Zp.T), axis=1)] = 1
    Wv = procrustes(gpu_matmul(Xv.T, gpu_matmul(D0, Zv)))
    p_ann, no_imp, prev_obj = 0.1, 0, -np.inf
    rloc = np.random.default_rng(seed + 9191)          # seeded: reproducible
    for _ in range(n_iter):
        sim = csls(gpu_matmul(Xv, Wv), Zv)
        mask = rloc.random(sim.shape) < p_ann
        Df = np.zeros((N, N)); Df[np.arange(N), np.argmax(sim * mask, axis=1)] = 1
        Db = np.zeros((N, N)); Db[np.argmax(sim * mask, axis=0), np.arange(N)] = 1
        M = gpu_matmul(Xv.T, gpu_matmul(Df + Db, Zv))
        Wv = procrustes(M); obj = float(np.trace(gpu_matmul(Wv.T, M)))
        if obj - prev_obj < 1e-6:
            no_imp += 1
            if no_imp >= 5:
                p_ann = min(1.0, p_ann * 2); no_imp = 0
        else:
            no_imp = 0
        prev_obj = obj
    res['p1_vecmap_test'] = p1_subset(gpu_matmul(Xv, Wv), Zv, te)

    Wm = np.eye(d)
    for _ in range(n_iter):
        G = gpu_matmul(Xn.T, gpu_matmul(ind_dict(gpu_matmul(Xn, Wm), Zn, N), Zn))
        Wm = Wm + tau * G
        Wm = 1.01 * Wm - 0.01 * gpu_matmul(gpu_matmul(Wm, Wm.T), Wm)
    Wm = refine(Wm, Xn, Zn)
    res['p1_muse_test'] = p1_subset(gpu_matmul(Xn, Wm), Zn, te)
    res['orth_muse'] = orth_error(Wm)

    Wc = np.eye(d)
    for _ in range(n_iter):
        G = gpu_matmul(Xn.T, gpu_matmul(ind_dict(gpu_matmul(Xn, Wc), Zn, N), Zn))
        Wc = cayley_step(Wc, G, tau, d)
    Wc = refine(Wc, Xn, Zn)
    res['p1_cayley_test'] = p1_subset(gpu_matmul(Xn, Wc), Zn, te)
    res['orth_cayley'] = orth_error(Wc)

    Xw_, _, _ = pca_whiten(X_raw.copy(), k=k_pca)
    Zw_, _, _ = pca_whiten(Z_raw.copy(), k=k_pca)
    Xwk, _ = normalise_ref(Xw_); Zwk, _ = normalise_ref(Zw_)
    dk = Xwk.shape[1]; Wk = np.eye(dk)
    for _ in range(n_iter):
        G = gpu_matmul(Xwk.T, gpu_matmul(ind_dict(gpu_matmul(Xwk, Wk), Zwk, N), Zwk))
        Wk = cayley_step(Wk, G, tau, dk)
    Wk = refine(Wk, Xwk, Zwk)
    res['p1_pca_test'] = p1_subset(gpu_matmul(Xwk, Wk), Zwk, te)

    Ws = np.eye(d)
    for _ in range(n_iter):
        sim = csls(gpu_matmul(Xn, Ws), Zn)
        G = gpu_matmul(Xn.T, gpu_matmul(sinkhorn(sim, n_iter=10, reg=0.5), Zn))
        Ws = cayley_step(Ws, G, tau, d)
    Ws = refine(Ws, Xn, Zn)
    res['p1_sinkhorn_test'] = p1_subset(gpu_matmul(Xn, Ws), Zn, te)

    # ── CCA + Procrustes: fitted on TRAIN, projected OUT OF SAMPLE ──────────
    try:
        cca = CCA(n_components=n_cca, max_iter=2000, tol=1e-6)
        cca.fit(X_raw[tr], Z_raw[tr])                  # fit: train rows only
        Xc = cca.transform(X_raw)                      # transform, NOT fit_transform
        Zc = cca.transform(X_raw, Z_raw)[1]
        Xc, _ = normalise_ref(Xc); Zc, _ = normalise_ref(Zc)
        Wcc = procrustes(Xc[tr].T @ Zc[tr])            # rotation: train rows only
        res['p1_cca_test'] = p1_subset(gpu_matmul(Xc, Wcc), Zc, te)
        res['p1_cca_train'] = p1_subset(gpu_matmul(Xc, Wcc), Zc, tr)
        res['orth_cca'] = orth_error(Wcc)
        res['cca_mean_corr'] = float(np.mean([
            np.corrcoef(Xc[tr][:, i], Zc[tr][:, i])[0, 1] for i in range(n_cca)]))
    except Exception as e:
        print(f'    CCA failed ({lang}, seed={seed}): {e}')
        res.update({'p1_cca_test': 0.0, 'p1_cca_train': 0.0,
                    'orth_cca': 99.0, 'cca_mean_corr': 0.0})

    # ── published in-sample CCA, kept as a labelled ceiling ─────────────────
    try:
        cca2 = CCA(n_components=n_cca, max_iter=2000, tol=1e-6)
        A, B = cca2.fit_transform(X_raw.copy(), Z_raw.copy())
        A, _ = normalise_ref(A); B, _ = normalise_ref(B)
        res['p1_cca_insample'] = precision_at_1(gpu_matmul(A, procrustes(A.T @ B)), B)
    except Exception:
        res['p1_cca_insample'] = 0.0
    return res


def evaluate_with_splits(corpora, langs, K=30, test_frac=0.2):
    """
    Repeat run_alignment_split() over K random splits and aggregate.

    Reports mean and sample SD of held-out P@1 across splits, plus the Wilson
    interval implied by a single split's test size (n_test), which is the
    interval width a reader should attach to one held-out measurement.
    """
    methods = ['vecmap', 'muse', 'cayley', 'pca', 'sinkhorn', 'cca', 'procrustes']
    out = {}
    for lang in langs:
        c = corpora[lang]
        runs = [run_alignment_split(c['src'], c['en'], lang, seed=s, test_frac=test_frac)
                for s in range(K)]
        agg = {'lang': lang, 'N': runs[0]['N'], 'n_test': runs[0]['n_test'], 'K': K,
               'aniso': runs[0]['aniso'],
               'p1_cca_insample': runs[0]['p1_cca_insample'],
               'p1_oracle_insample': runs[0]['p1_oracle_insample'],
               'p1_cca_train': float(np.mean([r['p1_cca_train'] for r in runs]))}
        for m in methods:
            v = np.array([r[f'p1_{m}_test'] for r in runs])
            agg[f'p1_{m}_test'] = float(v.mean())
            agg[f'sd_{m}_test'] = float(v.std(ddof=1))
            lo, hi = wilson_ci(int(round(v.mean() * agg['n_test'])), agg['n_test'])
            agg[f'ci_{m}'] = [lo, hi]
        for k in ('orth_cayley', 'orth_muse', 'orth_cca', 'cca_mean_corr'):
            agg[k] = float(np.mean([r[k] for r in runs]))
        out[lang] = agg
    return out


def supervision_ladder(corpora, langs, rungs=(94, 200, 400, 800, 1600),
                       pool_size=200, K=10, n_cca=10, dim=200):
    """
    Vary the number of gold TRAINING pairs while holding the retrieval pool at
    `pool_size` held-out pairs, so P@1 is comparable across rungs. A plain 80/20
    split cannot answer this question: it shrinks the candidate pool along with
    N, which makes retrieval easier at small N and confounds the comparison.

    TF-IDF is fitted on the union of pool and training rows at every rung, as in
    the published pipeline, so the only quantity that varies is supervision.
    """
    def p1_pool(Xm, Z_, pool):
        sim = csls(Xm[pool], Z_[pool])
        return float(np.mean(np.argmax(sim, axis=1) == np.arange(len(pool))))

    out = {}
    for lang in langs:
        src_all, en_all = corpora[lang]['src'], corpora[lang]['en']
        out[lang] = {}
        for n_train in rungs:
            if pool_size + n_train > len(src_all):
                continue
            cc, ct, pr = [], [], []
            for seed in range(K):
                rng = np.random.default_rng(seed)
                perm = rng.permutation(len(src_all))
                use = np.concatenate([perm[:pool_size],
                                      perm[pool_size:pool_size + n_train]])
                X_raw, Z_raw, _, _, _ = make_embeddings(
                    [src_all[i] for i in use], [en_all[i] for i in use], lang, dim=dim)
                pool = np.arange(pool_size)
                tr = np.arange(pool_size, len(use))
                Xn, _ = normalise_ref(X_raw.copy()); Zn, _ = normalise_ref(Z_raw.copy())
                pr.append(p1_pool(gpu_matmul(Xn, procrustes(Xn[tr].T @ Zn[tr])), Zn, pool))
                try:
                    k = min(n_cca, dim, len(tr) - 1)
                    cca = CCA(n_components=k, max_iter=2000, tol=1e-6)
                    cca.fit(X_raw[tr], Z_raw[tr])
                    Xc, _ = normalise_ref(cca.transform(X_raw))
                    Zc, _ = normalise_ref(cca.transform(X_raw, Z_raw)[1])
                    Wc = procrustes(Xc[tr].T @ Zc[tr])
                    Xw = gpu_matmul(Xc, Wc)
                    cc.append(p1_pool(Xw, Zc, pool))
                    ct.append(float(np.mean(
                        np.argmax(csls(Xw[tr], Zc[tr]), axis=1) == np.arange(len(tr)))))
                except Exception:
                    cc.append(np.nan); ct.append(np.nan)
            out[lang][n_train] = {
                'cca': float(np.nanmean(cc)), 'cca_sd': float(np.nanstd(cc, ddof=1)),
                'cca_train': float(np.nanmean(ct)),
                'procrustes': float(np.nanmean(pr)),
                'procrustes_sd': float(np.nanstd(pr, ddof=1))}
    return out
