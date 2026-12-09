#!/usr/bin/env python3
"""Held-out ablation with strengthened controls (Revision V2; reviewers 1, 2 #5, 3 #6).

For one FLORES-200 language and split, with train-only preprocessing (as
run_xai_ablation.py / run_ridge_xai.py), supervised Procrustes and ridge CCA (the
split's validation-selected setting, held fixed) are refitted on the training rows
after a set A of source n-gram columns is removed, and held-out P@1 is recorded.

Sets A, for k in TOPK:
  top          the k n-grams with the largest mean |phi_a| over the TRAINING pairs
               (each model ranks with its own exact attribution)
  random       R_RANDOM uniformly random k-sets (shared by the two models), so the
               full null distribution is available per split
  match_df     R_MATCH sets matched to `top` on document frequency in the training
               rows. TfidfVectorizer's IDF is a strictly decreasing function of DF
               (smooth_idf), so DF matching is also IDF matching.
  match_mag    R_MATCH sets matched on mean raw TF-IDF value over the training rows
  match_len    R_MATCH sets matched on n-gram length (characters)
  freq         the k n-grams with the highest training document frequency
Matching: each n-gram of `top` is replaced by a random n-gram, not in `top`, from the
same decile of the covariate (exact length for match_len), without replacement.
Categories: every n-gram of a category against R_CAT random sets of the same size.

Every removal zeroes the source columns, re-normalises rows and refits vocabulary-
independent quantities (centring, CCA, rotation) on the training rows only; no held-
out row is used except to score retrieval over the full pool of N targets (CSLS).

usage: TFIDF_DIM=1000 RUNS=runs_d1000 run_ablation_controls.py --lang yoruba --seed 0 -o out.json
"""
import argparse, json, os, sys, time, warnings
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
sys.path.insert(0, HERE)
import numpy as np

TOPK = [10, 20, 50, 100]
R_RANDOM, R_MATCH, R_CAT = 100, 20, 30
MODELS = ('procrustes', 'ridge')


def evaluate(X_raw, Z_raw, tr, te, setting, drop, models=MODELS):
    """Held-out P@1 of the requested models with source columns `drop` removed."""
    from anisomorphism.alignment import _row_unit
    from anisomorphism.utils import normalise_ref, p1_subset
    from anisomorphism import explain as ex
    Xr = X_raw.copy()
    if drop is not None and len(drop):
        Xr[:, drop] = 0.0
    Xr = _row_unit(Xr)
    out = {}
    if 'procrustes' in models:
        X, _ = normalise_ref(Xr.copy(), Xr[tr].mean(0))
        Z, _ = normalise_ref(Z_raw.copy(), _row_unit(Z_raw[tr]).mean(0))
        W = ex.fit_procrustes(X, Z, tr)
        out['procrustes'] = p1_subset(X @ W, Z, te)
    if 'ridge' in models:
        fit = ex.fit_ridge_cca_procrustes(Xr, Z_raw, tr, *setting)
        out['ridge'] = p1_subset(fit['P'] @ fit['W'], fit['Q'], te)
    return out


def matched_sets(top, cov, n_sets, rng, bins=10, exact=False):
    """Random sets with the covariate distribution of `top` (decile or exact match)."""
    d = len(cov)
    if exact:
        key = cov.astype(int)
    else:
        edges = np.unique(np.quantile(cov, np.linspace(0, 1, bins + 1)))
        key = np.clip(np.searchsorted(edges, cov, side='right') - 1, 0, len(edges) - 2)
    pool = np.setdiff1d(np.arange(d), top)
    sets = []
    for _ in range(n_sets):
        chosen, used = [], set()
        for a in top:
            cand = [b for b in pool[key[pool] == key[a]] if b not in used]
            if not cand:                       # empty stratum: nearest covariate value
                rest = np.array([b for b in pool if b not in used])
                b = int(rest[np.argmin(np.abs(cov[rest] - cov[a]))])
            else:
                b = int(rng.choice(cand))
            chosen.append(b); used.add(b)
        sets.append(np.array(chosen))
    return sets


def run(lang, seed):
    from anisomorphism.alignment import make_embeddings_train, split_indices
    from anisomorphism.utils import normalise_ref
    from anisomorphism import explain as ex
    from run_xai_exact import load
    from run_ridge_xai import ridge_setting
    src, en = load('flores', lang)
    tr, te = split_indices(len(src), seed)
    E = make_embeddings_train(src, en, lang, tr)
    Xr0, Zr = E['X_raw'], E['Z_raw']
    names = list(E['vec_x'].get_feature_names_out())
    d = len(names)
    setting, _ = ridge_setting(lang, seed)
    rng = np.random.default_rng(20_000 + seed)

    # importance on training pairs, per model (as run_xai_ablation / run_ridge_xai)
    X, Z = E['X'], E['Z']
    W = ex.fit_procrustes(X, Z, tr)
    imp = {'procrustes': np.mean(np.abs(X[tr] * (Z[tr] @ W.T)), axis=0)}
    fit = ex.fit_ridge_cca_procrustes(Xr0, Zr, tr, *setting)
    imp['ridge'] = np.mean([np.abs(ex.cca_attribution(fit, Xr0[i], Zr[i])['phi']) for i in tr], axis=0)

    # covariates, training rows only
    df = (Xr0[tr] > 0).sum(0).astype(float)
    mag = Xr0[tr].mean(0)
    length = np.array([len(g) for g in names], float)
    cats = np.array([ex.ngram_category(g) for g in names])

    res = {'lang': lang, 'seed': seed, 'n_train': int(len(tr)), 'n_test': int(len(te)),
           'setting': list(setting), 'd': d, 'R_RANDOM': R_RANDOM, 'R_MATCH': R_MATCH, 'R_CAT': R_CAT}
    res['baseline'] = evaluate(Xr0, Zr, tr, te, setting, None)
    t0 = time.time()
    res['topk'] = {}
    for k in TOPK:
        rk = {}
        rand = [rng.choice(d, size=k, replace=False) for _ in range(R_RANDOM)]
        rk['random'] = [evaluate(Xr0, Zr, tr, te, setting, A) for A in rand]
        freq = np.argsort(-df, kind='stable')[:k]
        rk['freq'] = evaluate(Xr0, Zr, tr, te, setting, freq)
        rk['top'], rk['match_df'], rk['match_mag'], rk['match_len'] = {}, {}, {}, {}
        rk['covariates'] = {}
        for m in MODELS:
            top = np.argsort(-imp[m])[:k]
            rk['top'][m] = evaluate(Xr0, Zr, tr, te, setting, top, (m,))[m]
            rk['covariates'][m] = {'top_df_mean': float(df[top].mean()), 'all_df_mean': float(df.mean()),
                                   'top_mag_mean': float(mag[top].mean()), 'all_mag_mean': float(mag.mean()),
                                   'top_len_mean': float(length[top].mean()), 'all_len_mean': float(length.mean()),
                                   'top_freq_overlap': int(len(set(top) & set(freq)))}
            for name, cov, exact in (('match_df', df, False), ('match_mag', mag, False), ('match_len', length, True)):
                sets = matched_sets(top, cov, R_MATCH, rng, exact=exact)
                rk[name][m] = [evaluate(Xr0, Zr, tr, te, setting, A, (m,))[m] for A in sets]
        res['topk'][str(k)] = rk
        print(f'  {lang} s{seed} k={k} done ({time.time()-t0:.0f}s)', flush=True)

    res['categories'] = {}
    for c in sorted(set(cats)):
        idx = np.flatnonzero(cats == c)
        if len(idx) == d:
            continue
        res['categories'][c] = {'size': int(len(idx)),
                                'removed': evaluate(Xr0, Zr, tr, te, setting, idx),
                                'random': [evaluate(Xr0, Zr, tr, te, setting, rng.choice(d, size=len(idx), replace=False))
                                           for _ in range(R_CAT)]}
    res['seconds'] = time.time() - t0
    return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--lang', required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('-o', '--out', required=True)
    a = ap.parse_args()
    r = run(a.lang, a.seed)
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    json.dump(r, open(a.out, 'w'))
    print('wrote', a.out, f"({r['seconds']:.0f}s)")
