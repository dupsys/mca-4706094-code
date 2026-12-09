#!/usr/bin/env python3
"""Two further matched controls for the held-out ablation (Revision V2; reviewer 1):
features matched on cross-lingual correlation and on mutual information.

Same splits, fits, importance ranking (top), removal and evaluation as
run_ablation_controls.py; only the covariates differ. Computed on the TRAINING pairs:
  xcorr_a   max over English features b of |Pearson corr(x_a, z_b)| (raw TF-IDF columns)
  mi_a      max over English features b of the mutual information (nats) between the
            presence of source n-gram a and the presence of English feature b
R_MATCH sets per model and k, decile-matched to `top` (run_ablation_controls.matched_sets).

usage: TFIDF_DIM=1000 RUNS=runs_d1000 run_ablation_controls_xl.py --lang yoruba --seed 0 -o out.json
"""
import argparse, json, os, sys, time, warnings
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
sys.path.insert(0, HERE)
import numpy as np
from run_ablation_controls import evaluate, matched_sets, TOPK, R_MATCH, MODELS


def xcorr(X, Z):
    Xc = X - X.mean(0); Zc = Z - Z.mean(0)
    sx = np.sqrt((Xc ** 2).sum(0)); sz = np.sqrt((Zc ** 2).sum(0))
    C = (Xc.T @ Zc) / (np.outer(sx, sz) + 1e-300)
    return np.abs(C).max(1)


def binary_mi(X, Z):
    A = (X > 0).astype(float); B = (Z > 0).astype(float); n = len(A)
    p11 = (A.T @ B) / n
    pa = A.mean(0)[:, None]; pb = B.mean(0)[None, :]
    p10 = pa - p11; p01 = pb - p11; p00 = 1 - pa - pb + p11
    def term(pj, pm1, pm2):
        with np.errstate(divide='ignore', invalid='ignore'):
            t = pj * np.log(pj / (pm1 * pm2))
        return np.nan_to_num(t, nan=0.0, posinf=0.0, neginf=0.0)
    mi = term(p11, pa, pb) + term(p10, pa, 1 - pb) + term(p01, 1 - pa, pb) + term(p00, 1 - pa, 1 - pb)
    return mi.max(1)


def run(lang, seed):
    from anisomorphism.alignment import make_embeddings_train, split_indices
    from anisomorphism import explain as ex
    from run_xai_exact import load
    from run_ridge_xai import ridge_setting
    src, en = load('flores', lang)
    tr, te = split_indices(len(src), seed)
    E = make_embeddings_train(src, en, lang, tr)
    Xr0, Zr = E['X_raw'], E['Z_raw']
    setting, _ = ridge_setting(lang, seed)
    rng = np.random.default_rng(25_000 + seed)
    X, Z = E['X'], E['Z']
    W = ex.fit_procrustes(X, Z, tr)
    imp = {'procrustes': np.mean(np.abs(X[tr] * (Z[tr] @ W.T)), axis=0)}
    fit = ex.fit_ridge_cca_procrustes(Xr0, Zr, tr, *setting)
    imp['ridge'] = np.mean([np.abs(ex.cca_attribution(fit, Xr0[i], Zr[i])['phi']) for i in tr], axis=0)
    cov = {'match_xcorr': xcorr(Xr0[tr], Zr[tr]), 'match_mi': binary_mi(Xr0[tr], Zr[tr])}
    res = {'lang': lang, 'seed': seed, 'n_train': int(len(tr)), 'n_test': int(len(te)), 'R_MATCH': R_MATCH,
           'baseline': evaluate(Xr0, Zr, tr, te, setting, None), 'topk': {}}
    t0 = time.time()
    for k in TOPK:
        rk = {'top': {}, 'covariates': {}}
        for m in MODELS:
            top = np.argsort(-imp[m])[:k]
            rk['top'][m] = evaluate(Xr0, Zr, tr, te, setting, top, (m,))[m]
            rk['covariates'][m] = {f'top_{c}_mean': float(v[top].mean()) for c, v in cov.items()}
            rk['covariates'][m].update({f'all_{c}_mean': float(v.mean()) for c, v in cov.items()})
            for name, v in cov.items():
                rk.setdefault(name, {})[m] = [evaluate(Xr0, Zr, tr, te, setting, A, (m,))[m]
                                              for A in matched_sets(top, v, R_MATCH, rng)]
        res['topk'][str(k)] = rk
        print(f'  {lang} s{seed} k={k} ({time.time()-t0:.0f}s)', flush=True)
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
    print('wrote', a.out)
