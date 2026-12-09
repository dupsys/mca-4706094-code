#!/usr/bin/env python3
"""Does attribution transfer grow with fit? A graded sweep of ridge CCA settings.

The main ablation contrasts one underfitted configuration (CCA-10) with two that fit
well (Procrustes, tuned ridge CCA). Here the same estimator is moved from underfitted
to well fitted by fixed settings, not selected ones:
  capacity ladder      k in {2, 5, 10, 25, 50, 100, 200}, lambda = 0.3, corr weighting
  regularisation ladder k = 200, lambda in {0.001, 0.01, 0.1, 1, 3, 10}, corr weighting
plus supervised Procrustes as a reference. For every setting and split: training and
held-out P@1, the exact attribution of every training gold pair (mean |phi| per
n-gram), and held-out P@1 after removing the top-k n-grams by that importance or k
random n-grams. The random sets are drawn once per split (seed 10,000 + s) and reused
for every setting, so settings differ only in which model is fitted. Removal zeroes
the source column, re-normalises rows and refits CCA, centring and rotation on the
training rows, as in run_ridge_xai.py.

Same splits, train-only TF-IDF (d = 200) and CSLS retrieval as the main runs.

usage: run_reg_sweep.py [--langs ...] [-k 15] [--repeats 3] -o runs/xai/regsweep/flores_<lang>.json
"""
import argparse, json, os, sys, time, warnings
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
sys.path.insert(0, HERE)
import numpy as np
from anisomorphism import LANGS
from anisomorphism.alignment import make_embeddings_train, split_indices, _row_unit, DIM
from anisomorphism.utils import normalise_ref, p1_subset
from anisomorphism import explain as ex
from run_xai_exact import load
from run_xai_ablation import corrected_t

KS = [2, 5, 10, 25, 50, 100, 200] + ([400, DIM] if DIM > 200 else [])   # capacity ladder up to d
LAMS = [0.001, 0.01, 0.1, 1, 3, 10]
SETTINGS = ([('ridge', k, 0.3, 'corr') for k in KS] +
            [('ridge', DIM, lam, 'corr') for lam in LAMS] + [('procrustes', None, None, None)])
TOPK = [10, 20, 50]


def label(s):
    return 'procrustes' if s[0] == 'procrustes' else f'k{s[1]}_lam{s[2]}_{s[3]}'


def ridge_importance(fit, Xr, rows):
    """Mean |phi| over `rows`, vectorised form of explain.cca_attribution (checked below)."""
    cca = fit['cca']
    S = Xr[rows] - cca._x_mean                             # _x_std is 1 for RidgeCCA
    P = S @ cca.x_rotations_
    a1 = np.linalg.norm(P, axis=1) + ex.EPS
    a2 = np.linalg.norm(P / a1[:, None] - fit['mu_p'], axis=1) + ex.EPS
    T = fit['Q'][rows] @ fit['W'].T                        # t_i = W v_z(i)
    phi = S * (T @ cca.x_rotations_.T) / (a1 * a2)[:, None]
    return np.abs(phi).mean(0), phi


def fit_eval(X_raw, Z_raw, tr, te, s, drop=None):
    """(held-out P@1, training P@1, importance on training pairs) for setting s."""
    Xr = X_raw.copy()
    if drop is not None and len(drop):
        Xr[:, drop] = 0.0
    Xr = _row_unit(Xr)
    if s[0] == 'procrustes':
        X, _ = normalise_ref(Xr.copy(), Xr[tr].mean(0))
        Z, _ = normalise_ref(Z_raw.copy(), _row_unit(Z_raw[tr]).mean(0))
        W = ex.fit_procrustes(X, Z, tr)
        imp = np.mean(np.abs(X[tr] * (Z[tr] @ W.T)), axis=0)
        return p1_subset(X @ W, Z, te), p1_subset(X @ W, Z, tr), imp
    fit = ex.fit_ridge_cca_procrustes(Xr, Z_raw, tr, s[1], s[2], s[3])
    imp, phi = ridge_importance(fit, Xr, tr)
    if drop is None:                                       # identity check on 3 rows
        for j in (0, 1, len(tr) - 1):
            ref = ex.cca_attribution(fit, Xr[tr[j]], Z_raw[tr[j]])['phi']
            assert np.allclose(phi[j], ref, atol=1e-12), 'vectorised attribution mismatch'
    return p1_subset(fit['P'] @ fit['W'], fit['Q'], te), p1_subset(fit['P'] @ fit['W'], fit['Q'], tr), imp


def run_split(src, en, lang, seed, repeats):
    tr, te = split_indices(len(src), seed)
    E = make_embeddings_train(src, en, lang, tr)
    X_raw, Z_raw = E['X_raw'], E['Z_raw']
    d = X_raw.shape[1]
    rng = np.random.default_rng(10_000 + seed)
    rand_sets = {k: [rng.choice(d, size=k, replace=False) for _ in range(repeats)] for k in TOPK}
    res = {'seed': seed, 'n_train': int(len(tr)), 'n_test': int(len(te)), 'settings': {}}
    for s in SETTINGS:
        te_p, tr_p, imp = fit_eval(X_raw, Z_raw, tr, te, s)
        r = {'test': te_p, 'train': tr_p}
        order = np.argsort(-imp)
        for k in TOPK:
            r[f'top{k}'] = fit_eval(X_raw, Z_raw, tr, te, s, order[:k])[0]
            draws = [fit_eval(X_raw, Z_raw, tr, te, s, ix)[0] for ix in rand_sets[k]]
            r[f'randk{k}'] = float(np.mean(draws))
            r[f'randk{k}_draws'] = [float(x) for x in draws]   # V2: full random distribution
        res['settings'][label(s)] = r
    return res


def summarise(runs):
    n_tr, n_te = runs[0]['n_train'], runs[0]['n_test']
    out = {}
    for lab in runs[0]['settings']:
        g = lambda key: np.array([r['settings'][lab][key] for r in runs])
        row = {'test': float(g('test').mean()), 'train': float(g('train').mean())}
        for k in TOPK:
            exc = g(f'randk{k}') - g(f'top{k}')            # excess loss of top-k over random
            m, ci, p = corrected_t(exc, n_tr, n_te)
            row[f'excess{k}'] = {'mean': m, 'ci': ci, 'p': p,
                                 'relative': float(exc.mean() / g('test').mean()) if g('test').mean() else None}
        out[lab] = row
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--langs', nargs='*', default=LANGS)
    ap.add_argument('-k', '--splits', type=int, default=15)
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--topk', nargs='*', type=int, default=None,
                    help='removal sizes (default 10 20 50); V2 rerun: --topk 50 --repeats 50')
    ap.add_argument('--seeds', nargs='*', type=int, default=None, help='run only these splits')
    ap.add_argument('-o', '--out', required=True)
    a = ap.parse_args()
    if a.topk:
        TOPK[:] = a.topk
    out = {'K': a.splits, 'repeats': a.repeats, 'topk': TOPK,
           'settings': [label(s) for s in SETTINGS], 'langs': {}}
    for lang in a.langs:
        t0 = time.time()
        src, en = load('flores', lang)
        runs = []
        for s in (a.seeds if a.seeds is not None else range(a.splits)):
            runs.append(run_split(src, en, lang, s, a.repeats))
            print(f'  {lang} s{s} ({time.time()-t0:.0f}s)', flush=True)
        if len(runs) < 2:                 # one split of a parallel run; merge_parts.py summarises
            out['part'] = True
            out['langs'][lang] = {'per_split': runs}
            os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
            json.dump(out, open(a.out, 'w'), ensure_ascii=False)
            continue
        summ = summarise(runs)
        out['langs'][lang] = {'summary': summ, 'per_split': runs}
        print(f'== {lang}', flush=True)
        for lab, r in summ.items():
            e = r['excess50']
            print(f"  {lab:<24} train {100*r['train']:6.2f} test {100*r['test']:6.2f}  "
                  f"excess@50 {100*e['mean']:+6.2f} [{100*e['ci'][0]:+.2f}, {100*e['ci'][1]:+.2f}] p={e['p']:.3g}",
                  flush=True)
        os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
        json.dump(out, open(a.out, 'w'), indent=1, ensure_ascii=False)
    print('wrote', a.out)
