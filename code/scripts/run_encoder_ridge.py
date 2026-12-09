#!/usr/bin/env python3
"""Ridge CCA + Procrustes on frozen encoder embeddings, tuned on training rows only.

Completes run_encoder_eval.py, which fits only the unregularised 10-component
CCA. Same splits (split_indices, seeds 0..K-1), training-row centring, CSLS
retrieval over the full pool and selection protocol as run_cca_diagnosis.py:
an inner 80/20 split of the training rows (seed + 1000) scores every grid point,
retrieving among training rows only; the best point is refitted on all training
rows and scored once on the held-out rows.

Grid: k in {10, 25, 50, 100, 150, 200, 400, d} (k <= d), lambda as in
run_cca_tuned.py, plain or correlation weighting. k may reach the encoder
dimension d because Procrustes on the encoders operates in all d dimensions.
For TF-IDF (--feature tfidf) the grid of run_cca_diagnosis.py is used, as a
check that this faster solver (one eigendecomposition per side, the ridge term
added to the eigenvalues) reproduces run_cca_tuned.fit_cca.

usage: run_encoder_ridge.py [--corpus flores|adage] [--feature labse afroxlmr]
                            [--langs ...] [-k K] -o runs/encoders/ridge_<corpus>_<lang>.json
"""
import argparse, json, os, sys, time, warnings
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
sys.path.insert(0, HERE)
import numpy as np
from anisomorphism import LANGS
from anisomorphism.alignment import make_embeddings_train, split_indices, _row_unit
from anisomorphism.utils import normalise_ref, procrustes
from anisomorphism.explain import svd_safe
from run_xai_exact import load
from run_xai_ablation import corrected_t
from run_cca_tuned import KS as KS_TFIDF, LAMS, WEIGHTS
from embed_encoders import path


class RidgePath:
    """Ridge CCA on fit rows for every lambda, sharing one eigendecomposition per side."""
    def __init__(self, A, B):
        self.ma, self.mb = A.mean(0), B.mean(0)
        Ac, Bc = A - self.ma, B - self.mb
        n = len(A)
        Caa, Cbb = Ac.T @ Ac / n, Bc.T @ Bc / n
        self.Cab = Ac.T @ Bc / n
        self.wa, self.Va = np.linalg.eigh(Caa)
        self.wb, self.Vb = np.linalg.eigh(Cbb)
        self.ta, self.tb = np.trace(Caa) / len(Caa), np.trace(Cbb) / len(Cbb)

    def solve(self, lam):
        Wa = (self.Va / np.sqrt(np.maximum(self.wa + lam * self.ta, 1e-12))) @ self.Va.T
        Wb = (self.Vb / np.sqrt(np.maximum(self.wb + lam * self.tb, 1e-12))) @ self.Vb.T
        U, s, Vt = svd_safe(Wa @ self.Cab @ Wb)
        return Wa @ U, Wb @ Vt.T, s


def csls(Xm, Zm, k=5):
    """utils.csls with a partial sort: the same k largest values, summed in the same
    (ascending) order, so the result is identical and faster for large pools."""
    c = Xm @ Zm.T
    rT = np.sort(np.partition(c, -k, axis=1)[:, -k:], axis=1).mean(1, keepdims=True)
    rS = np.sort(np.partition(c, -k, axis=0)[-k:, :], axis=0).mean(0, keepdims=True)
    return 2 * c - rT - rS


def score(A, B, rp, sol, k, w, fit_rows, pool, query):
    """Correct-per-query of ridge CCA (k, w) + Procrustes; retrieval from `pool`."""
    U, V, s = sol
    P, Q = (A[pool] - rp.ma) @ U[:, :k], (B[pool] - rp.mb) @ V[:, :k]
    if w == 'corr':
        P, Q = P * s[:k], Q * s[:k]
    pos = {r: i for i, r in enumerate(pool)}
    ff = np.array([pos[r] for r in fit_rows]); qq = np.array([pos[r] for r in query])
    P, _ = normalise_ref(P, _row_unit(P[ff]).mean(0))
    Q, _ = normalise_ref(Q, _row_unit(Q[ff]).mean(0))
    W = procrustes(P[ff].T @ Q[ff])
    S = csls(P @ W, Q)
    return S[qq].argmax(1) == qq, float(np.mean(S[ff].argmax(1) == ff))


def run_split(A, B, seed, ks):
    N = len(A)
    tr, te = split_indices(N, seed)
    ip = np.random.default_rng(seed + 1000).permutation(tr)
    n_iv = int(round(0.2 * len(tr)))
    iv, itr = np.sort(ip[:n_iv]), np.sort(ip[n_iv:])
    allrows = np.arange(N)
    rp_in, rp_all = RidgePath(A[itr], B[itr]), RidgePath(A[tr], B[tr])
    grid, val, test, train = [], [], [], []
    for lam in LAMS:
        s_in, s_all = rp_in.solve(lam), rp_all.solve(lam)
        for k in ks:
            for w in WEIGHTS:
                grid.append(f'{k}|{lam}|{w}')
                val.append(float(score(A, B, rp_in, s_in, k, w, itr, tr, iv)[0].mean()))
                t, trp = score(A, B, rp_all, s_all, k, w, tr, allrows, te)
                test.append(float(t.mean())); train.append(trp)
    best = int(np.argmax(val))
    return {'seed': seed, 'n_train': int(len(tr)), 'n_test': int(len(te)),
            'chosen': grid[best], 'val': val[best], 'test': test[best], 'train': train[best],
            'grid': grid, 'grid_val': val, 'grid_test': test, 'grid_train': train}


def features(feat, corpus, lang, src, en, seed):
    if feat == 'tfidf':
        tr, _ = split_indices(len(src), seed)
        E = make_embeddings_train(src, en, lang, tr)
        return E['X_raw'], E['Z_raw']
    return (np.load(path(feat, corpus, lang, 'src')).astype(float),
            np.load(path(feat, corpus, lang, 'en')).astype(float))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--corpus', choices=['flores', 'adage'], default='flores')
    ap.add_argument('--feature', nargs='*', default=['labse', 'afroxlmr'])
    ap.add_argument('--langs', nargs='*', default=None)
    ap.add_argument('-k', '--splits', type=int, default=None)
    ap.add_argument('-o', '--out', required=True)
    a = ap.parse_args()
    langs = a.langs or (LANGS if a.corpus == 'flores' else ['yoruba'])
    K = a.splits or (15 if a.corpus == 'flores' else 30)
    out = {'corpus': a.corpus, 'K': K, 'lams': LAMS, 'weights': WEIGHTS, 'langs': {}}
    for lang in langs:
        src, en = load(a.corpus, lang)
        out['langs'][lang] = {}
        for feat in a.feature:
            t0 = time.time()
            runs = []
            for s in range(K):
                A, B = features(feat, a.corpus, lang, src, en, s)
                d = A.shape[1]
                ks = KS_TFIDF if feat == 'tfidf' else [k for k in (10, 25, 50, 100, 150, 200, 400) if k < d] + [d]
                runs.append(run_split(A, B, s, ks))
                r = runs[-1]
                print(f"  {lang} {feat} s{s}: ridge {100*r['test']:.2f} train {100*r['train']:.2f} "
                      f"({r['chosen']}) {time.time()-t0:.0f}s", flush=True)
            v = np.array([r['test'] for r in runs])
            ch = [r['chosen'] for r in runs]
            summ = {'ks': ks, 'test': {'mean': float(v.mean()), 'sd': float(v.std(ddof=1))},
                    'train': float(np.mean([r['train'] for r in runs])),
                    'testpicked': float(np.mean([max(r['grid_test']) for r in runs])),
                    'chosen_counts': {g: ch.count(g) for g in sorted(set(ch), key=ch.count, reverse=True)}}
            out['langs'][lang][feat] = {'summary': summ, 'per_split': runs}
            print(f"== {a.corpus}/{lang} {feat}: held-out {100*v.mean():.2f} ± {100*v.std(ddof=1):.2f}  "
                  f"train {100*summ['train']:.2f}  test-picked {100*summ['testpicked']:.2f}  "
                  f"chosen {list(summ['chosen_counts'].items())[:3]}", flush=True)
            os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
            json.dump(out, open(a.out, 'w'))
    print('wrote', a.out)
