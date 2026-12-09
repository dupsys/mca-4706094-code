#!/usr/bin/env python3
"""Why does supervised Procrustes beat CCA (M3) on FLORES-200, and is CCA under-tuned?

Same 80/20 splits (split_indices, seeds 0..K-1), train-only preprocessing
(make_embeddings_train), CSLS retrieval over the full pool of N, as the XAI and
encoder runs. Per split:

  procrustes   supervised orthogonal Procrustes on the 200-d TF-IDF rows
  cca10        CCA (10 comp.) + Procrustes as in the manuscript (scikit-learn, unregularised)
  ridge CCA    closed-form ridge CCA (run_cca_tuned.fit_cca) + Procrustes over the grid
               k x lam x weighting; projected rows centred on training means only

Selection uses an inner 80/20 split of the training rows (seed + 1000): every grid
point is fitted on the inner-training rows and scored on the inner-validation rows
(retrieval among training rows). The chosen point is refitted on all training rows
and scored once on the test rows. Validation P@1 is stored for every grid point so
that restricted selections (k = 10 only; plain weighting only) can be made post hoc,
again on validation scores only. Test P@1 per grid point is stored for reference.

Per test query the script also stores correctness under procrustes / cca10 /
selected ridge CCA, the source length in tokens and the number of source n-grams
present, for error analysis.

usage: run_cca_diagnosis.py [--langs ...] [-k 15] [--dim 200] -o runs/diagnosis/flores_<lang>.json
"""
import argparse, json, os, sys, time, warnings
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
sys.path.insert(0, HERE)
import numpy as np
from anisomorphism import LANGS
from anisomorphism.alignment import make_embeddings_train, split_indices, _row_unit, DIM
from anisomorphism.utils import normalise_ref, procrustes, p1_subset, csls
from anisomorphism import explain as ex
from run_xai_exact import load
from run_cca_tuned import fit_cca, project, corrected_t, KS, LAMS, WEIGHTS
from run_encoder_ridge import run_split as select_fast


def grid_ks(dim):
    """The d = 200 grid, or for a larger cap the encoder grid of run_encoder_ridge.py (k up to d)."""
    return KS if dim == 200 else [k for k in (10, 25, 50, 100, 150, 200, 400) if k < dim] + [dim]


def centre_on(P, rows):
    P, _ = normalise_ref(P.copy(), _row_unit(P[rows]).mean(0))
    return P


def ridge_cca_scores(Xr, Zr, fit_rows, pool, query, k, lam, w):
    """Fit ridge CCA + Procrustes on fit_rows; return (correct per query, P@1 on fit_rows)."""
    fit = fit_cca(Xr[fit_rows], Zr[fit_rows], k, lam)
    P, Q = project(Xr[pool], Zr[pool], fit, w)
    pos = {r: i for i, r in enumerate(pool)}
    ff = np.array([pos[r] for r in fit_rows]); qq = np.array([pos[r] for r in query])
    P, Q = centre_on(P, ff), centre_on(Q, ff)
    W = procrustes(P[ff].T @ Q[ff])
    S = csls(P @ W, Q)
    return S[qq].argmax(1) == qq, float(np.mean(S[ff].argmax(1) == ff))


def run_split(lang, src, en, seed, dim):
    N = len(src)
    tr, te = split_indices(N, seed)
    E = make_embeddings_train(src, en, lang, tr, dim=dim)
    X, Z, Xr, Zr = E['X'], E['Z'], E['X_raw'], E['Z_raw']
    allrows = np.arange(N)

    W = ex.fit_procrustes(X, Z, tr)
    S = csls(X @ W, Z)
    ok_proc = S[te].argmax(1) == te
    tr_proc = float(np.mean(S[tr].argmax(1) == tr))

    f = ex.fit_cca_procrustes(Xr, Zr, tr)
    S = csls(f['P'] @ f['W'], f['Q'])
    ok_cca10 = S[te].argmax(1) == te
    tr_cca10 = float(np.mean(S[tr].argmax(1) == tr))

    ip = np.random.default_rng(seed + 1000).permutation(tr)
    n_iv = int(round(0.2 * len(tr)))
    iv, itr = np.sort(ip[:n_iv]), np.sort(ip[n_iv:])

    grid, val, test, train = [], [], [], []
    if dim == 200:
        for k in KS:
            for lam in LAMS:
                for w in WEIGHTS:
                    grid.append(f'{k}|{lam}|{w}')
                    v, _ = ridge_cca_scores(Xr, Zr, itr, tr, iv, k, lam, w)
                    t, trp = ridge_cca_scores(Xr, Zr, tr, allrows, te, k, lam, w)
                    val.append(float(v.mean())); test.append(float(t.mean())); train.append(trp)
    else:   # same inner split (seed + 1000), one eigendecomposition per side and lambda
        g = select_fast(Xr, Zr, seed, grid_ks(dim))
        grid, val, test, train = g['grid'], g['grid_val'], g['grid_test'], g['grid_train']
    best = int(np.argmax(val))
    ok_ridge, _ = ridge_cca_scores(Xr, Zr, tr, allrows, te, *[t(x) for t, x in
                                   zip((int, float, str), grid[best].split('|'))])
    assert abs(ok_ridge.mean() - test[best]) < (1e-12 if dim == 200 else 5e-3), (ok_ridge.mean(), test[best])
    test[best] = float(ok_ridge.mean())

    present = (Xr[te] > 0).sum(1)
    ntok = np.array([len(src[q].split()) for q in te])
    return {'seed': seed, 'n_train': len(tr), 'n_test': len(te), 'dim': int(X.shape[1]),
            'procrustes': {'test': float(ok_proc.mean()), 'train': tr_proc},
            'cca10': {'test': float(ok_cca10.mean()), 'train': tr_cca10},
            'ridge': {'chosen': grid[best], 'val': val[best], 'test': test[best], 'train': train[best]},
            'grid': grid, 'grid_val': val, 'grid_test': test, 'grid_train': train,
            'queries': {'q': te.tolist(), 'ok_procrustes': ok_proc.tolist(), 'ok_cca10': ok_cca10.tolist(),
                        'ok_ridge': ok_ridge.tolist(), 'n_present': present.tolist(),
                        'n_tokens': ntok.tolist()}}


def pick(run, keep):
    """Test P@1 of the grid point with the best validation P@1 among those `keep` accepts."""
    idx = [i for i, g in enumerate(run['grid']) if keep(g)]
    i = max(idx, key=lambda j: run['grid_val'][j])
    return run['grid_test'][i], run['grid'][i]


def summarise(runs):
    n_tr, n_te = runs[0]['n_train'], runs[0]['n_test']
    pro = np.array([r['procrustes']['test'] for r in runs])
    out = {}
    variants = {
        'procrustes': [r['procrustes']['test'] for r in runs],
        'cca10': [r['cca10']['test'] for r in runs],
        'ridge_tuned': [r['ridge']['test'] for r in runs],
        'ridge_k10_tuned': [pick(r, lambda g: g.startswith('10|'))[0] for r in runs],
        'ridge_plain_tuned': [pick(r, lambda g: g.endswith('plain'))[0] for r in runs],
        'ridge_k200_lam_tuned': [pick(r, lambda g: g.startswith(f"{r['dim']}|"))[0] for r in runs],   # k = d
        'ridge_testpicked': [max(r['grid_test']) for r in runs],
    }
    for name, v in variants.items():
        v = np.array(v)
        row = {'mean': float(v.mean()), 'sd': float(v.std(ddof=1))}
        if name != 'procrustes':
            m, ci, p = corrected_t(v - pro, n_tr, n_te)
            d = v - pro
            row['minus_procrustes'] = {'mean': m, 'ci': ci, 'p': p, 'ahead': int((d > 0).sum()),
                                       'tied': int((d == 0).sum()), 'behind': int((d < 0).sum())}
        out[name] = row
    out['train'] = {m: float(np.mean([r[m]['train'] for r in runs])) for m in ('procrustes', 'cca10', 'ridge')}
    ch = [r['ridge']['chosen'] for r in runs]
    out['chosen_counts'] = {g: ch.count(g) for g in sorted(set(ch), key=ch.count, reverse=True)}
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--langs', nargs='*', default=LANGS)
    ap.add_argument('-k', '--splits', type=int, default=15)
    ap.add_argument('--dim', type=int, default=DIM)
    ap.add_argument('-o', '--out', required=True)
    a = ap.parse_args()
    out = {'K': a.splits, 'dim': a.dim, 'grid': {'k': grid_ks(a.dim), 'lam': LAMS, 'weight': WEIGHTS}, 'langs': {}}
    for lang in a.langs:
        t0 = time.time()
        src, en = load('flores', lang)
        runs = []
        for s in range(a.splits):
            runs.append(run_split(lang, src, en, s, a.dim))
            r = runs[-1]
            print(f"  {lang} s{s}: proc {100*r['procrustes']['test']:.1f} cca10 {100*r['cca10']['test']:.1f} "
                  f"ridge {100*r['ridge']['test']:.1f} ({r['ridge']['chosen']}) {time.time()-t0:.0f}s", flush=True)
        summ = summarise(runs)
        out['langs'][lang] = {'summary': summ, 'per_split': runs}
        print(f'== {lang} dim={a.dim}', json.dumps({k: (round(100 * v['mean'], 2) if 'mean' in v else v)
                                               for k, v in summ.items() if k != 'chosen_counts'}), flush=True)
        os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
        json.dump(out, open(a.out, 'w'))
    print('wrote', a.out)
