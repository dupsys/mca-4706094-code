#!/usr/bin/env python3
"""Out-of-sample CCA component sweep on the adage corpus (paper Fig. 6B, Section VI-D).

Sixteen configurations: n in {1,2,3,5,10,20,40} without prior reduction, and
n in {2,5,10} after PCA to 10, 30 or 50 dimensions. For each of K = 20 random
80/20 splits (seeds 0..19, the split of run_alignment_split), CCA
(scikit-learn, max_iter=2000) and the subsequent Procrustes rotation are fitted
on the training rows; the optional PCA is fitted on the training rows too.
Held-out P@1 is scored on the test rows against the full target pool, and
training-row P@1 is kept as a diagnostic.

--dedup removes the six duplicated adages (rows 18, 19, 20, 21, 94, 98; see
run_adage_dedup.py), giving N = 111.

usage: run_cca_sweep.py [--dedup] [--check <cca_sweep.json>] -o <out.json>
"""
import argparse, importlib.util, json, os, sys, warnings
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
import numpy as np
from sklearn.cross_decomposition import CCA
from sklearn.decomposition import PCA
from anisomorphism import load_original_corpora
from anisomorphism.alignment import make_embeddings
from anisomorphism.utils import normalise_ref, procrustes, p1_subset

CONFIGS = [(n, None) for n in (1, 2, 3, 5, 10, 20, 40)] + \
          [(n, p) for p in (10, 30, 50) for n in (2, 5, 10)]
DUPS = [18, 19, 20, 21, 94, 98]


def split(N, seed):
    perm = np.random.default_rng(seed).permutation(N)
    n_te = max(2, int(round(0.2 * N)))
    return np.sort(perm[n_te:]), np.sort(perm[:n_te])


def one(X, Z, tr, te, n, pre):
    if pre is not None:
        px, pz = PCA(pre).fit(X[tr]), PCA(pre).fit(Z[tr])
        X, Z = px.transform(X), pz.transform(Z)
    cca = CCA(n_components=n, max_iter=2000, tol=1e-6).fit(X[tr], Z[tr])
    Xc, Zc = cca.transform(X, Z)
    Xc, _ = normalise_ref(Xc); Zc, _ = normalise_ref(Zc)
    W = procrustes(Xc[tr].T @ Zc[tr])
    return p1_subset(Xc @ W, Zc, te), p1_subset(Xc @ W, Zc, tr)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dedup', action='store_true')
    ap.add_argument('--check', help='stored sweep to compare against (N = 117 only)')
    ap.add_argument('-k', '--splits', type=int, default=20)
    ap.add_argument('-o', '--out', required=True)
    a = ap.parse_args()
    c = load_original_corpora(os.path.join(HERE, '..', '..', 'data', 'yoruba_adages', 'Yoruba_adage.xlsx'))['yoruba']
    src, en = c['src'], c['en']
    if a.dedup:
        keep = [i for i in range(len(src)) if i not in DUPS]
        src, en = [src[i] for i in keep], [en[i] for i in keep]
    X, Z, _, _, N = make_embeddings(src, en, 'yoruba')
    rows = []
    for n, pre in CONFIGS:
        te_s, tr_s = [], []
        for s in range(a.splits):
            tr, te = split(N, s)
            p_te, p_tr = one(X, Z, tr, te, n, pre)
            te_s.append(p_te); tr_s.append(p_tr)
        rows.append({'n_comp': n, 'pre_pca': pre, 'test': float(np.mean(te_s)),
                     'sd': float(np.std(te_s, ddof=1)), 'train': float(np.mean(tr_s)), 'per_split': te_s})
        print(f'n={n:<3} pre={str(pre):<5} held-out {100*rows[-1]["test"]:5.1f} ± {100*rows[-1]["sd"]:4.1f}  '
              f'train {100*rows[-1]["train"]:5.1f}', flush=True)
    best = max(rows, key=lambda r: r['test'])
    out = {'N': N, 'K': a.splits, 'dedup': a.dedup, 'sweep_yoruba': rows,
           'best': {k: best[k] for k in ('n_comp', 'pre_pca', 'test', 'sd', 'train')}}
    if a.check:
        ref = json.load(open(a.check))['sweep_yoruba']
        dev = max(abs(r['test'] - q['test']) + abs(r['train'] - q['train']) for r, q in zip(rows, ref))
        out['max_abs_dev_vs_stored'] = dev
        print('max deviation from stored sweep:', dev)
    json.dump(out, open(a.out, 'w'), indent=1)
    print('best', out['best'], '\nwrote', a.out)
