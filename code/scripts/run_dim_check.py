#!/usr/bin/env python3
"""The main FLORES-200 results repeated with a larger TF-IDF vocabulary (default d = 1000).

Everything follows the d = 200 runs except the feature cap: same splits (seeds
0..K-1), train-only vocabulary, IDF and centring, CSLS retrieval over the full pool.
Per split:
  accuracy   supervised Procrustes, and ridge CCA selected on an inner 80/20 split of
             the training rows (run_encoder_ridge.run_split; k in {10, 25, 50, 100,
             150, 200, 400, d}, lambda and weighting as in run_cca_tuned.py)
  E1         for ridge CCA at the selected setting: exact attribution of every
             held-out gold cosine, CSLS margins of the failures split into lexical
             and hubness parts, attribution mass on present and absent n-grams
  ablation   for both models: held-out P@1 after removing the top-k n-grams by mean
             |phi| on the training pairs or k random n-grams (seed 10,000 + s), and
             after stripping diacritics from the source text (vocabulary refitted)

usage: run_dim_check.py [--langs ...] [--dim 1000] [-k 15] -o runs/xai/dim1000/flores_<lang>.json
"""
import argparse, json, os, sys, time, warnings
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
sys.path.insert(0, HERE)
import numpy as np
from anisomorphism import LANGS
from anisomorphism.alignment import make_embeddings_train, split_indices
from anisomorphism import explain as ex
from run_xai_exact import load, summarise as summarise_e1
from run_xai_ablation import corrected_t, strip_diacritics
from run_encoder_ridge import run_split as select_ridge
from run_reg_sweep import fit_eval

TOPK = [10, 20, 50, 100]


def run_split(src, en, lang, seed, dim, repeats):
    tr, te = split_indices(len(src), seed)
    E = make_embeddings_train(src, en, lang, tr, dim=dim)
    Xr, Zr = E['X_raw'], E['Z_raw']
    names = list(E['vec_x'].get_feature_names_out())
    d = Xr.shape[1]
    ks = [k for k in (10, 25, 50, 100, 150, 200, 400) if k < d] + [d]
    sel = select_ridge(Xr, Zr, seed, ks)
    k, lam, w = sel['chosen'].split('|')
    ridge = ('ridge', int(k), float(lam), w)
    res = {'seed': seed, 'n_train': int(len(tr)), 'n_test': int(len(te)), 'd': d,
           'ridge_setting': sel['chosen'], 'ridge_val': sel['val'], 'conds': {}}

    # E1 for ridge CCA on the held-out queries
    fit = ex.fit_ridge_cca_procrustes(Xr, Zr, tr, *ridge[1:])
    Sc = (fit['P'] @ fit['W']) @ fit['Q'].T
    rT, rS = ex.csls_terms(Sc)
    csl = 2 * Sc - rT[:, None] - rS[None, :]
    phis, raws, correct, margins, err = [], [], [], [], 0.0
    for q in te:
        a = ex.cca_attribution(fit, Xr[q], Zr[q])
        err = max(err, abs(a['phi'].sum() + a['phi_bias'] - a['score']))
        top1 = int(np.argmax(csl[q]))
        phis.append(a['phi']); raws.append(Xr[q]); correct.append(top1 == q)
        margins.append(None if top1 == q else ex.csls_margin(Sc, q, q, top1, rS=rS))
    res['max_identity_error'] = err
    e1 = summarise_e1('ridge', phis, raws, names, correct, margins)
    res['ridge_e1'] = {'failures': e1['failures'],
                       'absent_correct': sum(v['absent'] or 0 for v in e1['mass_correct'].values()),
                       'absent_failed': sum(v['absent'] or 0 for v in e1['mass_failed'].values()),
                       'top_features': [t['ngram'] for t in e1['top_features'][:10]]}

    # ablation for both models
    rng = np.random.default_rng(10_000 + seed)
    rand_sets = {kk: [rng.choice(d, size=kk, replace=False) for _ in range(repeats)] for kk in TOPK}
    E2 = make_embeddings_train([strip_diacritics(s) for s in src], en, lang, tr, dim=dim)
    for m, s in (('procrustes', ('procrustes', None, None, None)), ('ridge', ridge)):
        te_p, tr_p, imp = fit_eval(Xr, Zr, tr, te, s)
        c = {'baseline': te_p, 'train': tr_p}
        order = np.argsort(-imp)
        for kk in TOPK:
            c[f'top{kk}'] = fit_eval(Xr, Zr, tr, te, s, order[:kk])[0]
            c[f'randk{kk}'] = float(np.mean([fit_eval(Xr, Zr, tr, te, s, ix)[0] for ix in rand_sets[kk]]))
        c['strip'] = fit_eval(E2['X_raw'], E2['Z_raw'], tr, te, s)[0]
        res['conds'][m] = c
    assert abs(res['conds']['ridge']['baseline'] - sel['test']) < 5e-3, (sel['test'], res['conds']['ridge']['baseline'])
    return res


def summarise(runs):
    n_tr, n_te = runs[0]['n_train'], runs[0]['n_test']
    out = {'d': runs[0]['d'],
           'ridge_chosen': {g: [r['ridge_setting'] for r in runs].count(g)
                            for g in sorted({r['ridge_setting'] for r in runs})},
           'hubness_dominant': sum(r['ridge_e1']['failures']['hubness_dominant'] for r in runs),
           'failures': sum(r['ridge_e1']['failures']['n'] for r in runs),
           'absent_correct': float(np.mean([r['ridge_e1']['absent_correct'] for r in runs])),
           'absent_failed': float(np.mean([r['ridge_e1']['absent_failed'] for r in runs])),
           'max_identity_error': max(r['max_identity_error'] for r in runs)}
    g = lambda m, c: np.array([r['conds'][m][c] for r in runs])
    for m in ('procrustes', 'ridge'):
        row = {'test': {'mean': float(g(m, 'baseline').mean()), 'sd': float(g(m, 'baseline').std(ddof=1))},
               'train': float(g(m, 'train').mean())}
        for kk in TOPK:
            mm, ci, p = corrected_t(g(m, f'randk{kk}') - g(m, f'top{kk}'), n_tr, n_te)
            row[f'excess{kk}'] = {'mean': mm, 'ci': ci, 'p': p}
        mm, ci, p = corrected_t(g(m, 'strip') - g(m, 'baseline'), n_tr, n_te)
        row['strip'] = {'mean': float(g(m, 'strip').mean()), 'minus_baseline': {'mean': mm, 'ci': ci, 'p': p}}
        out[m] = row
    mm, ci, p = corrected_t(g('ridge', 'baseline') - g('procrustes', 'baseline'), n_tr, n_te)
    out['ridge_minus_procrustes'] = {'mean': mm, 'ci': ci, 'p': p,
                                     'splits_ahead': int((g('ridge', 'baseline') > g('procrustes', 'baseline')).sum())}
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--langs', nargs='*', default=LANGS)
    ap.add_argument('--dim', type=int, default=1000)
    ap.add_argument('-k', '--splits', type=int, default=15)
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('-o', '--out', required=True)
    a = ap.parse_args()
    out = {'K': a.splits, 'dim': a.dim, 'repeats': a.repeats, 'topk': TOPK, 'langs': {}}
    for lang in a.langs:
        t0 = time.time()
        src, en = load('flores', lang)
        runs = []
        for s in range(a.splits):
            runs.append(run_split(src, en, lang, s, a.dim, a.repeats))
            r = runs[-1]['conds']
            print(f"  {lang} s{s} {runs[-1]['ridge_setting']} proc {100*r['procrustes']['baseline']:.2f} "
                  f"ridge {100*r['ridge']['baseline']:.2f} ({time.time()-t0:.0f}s)", flush=True)
        summ = summarise(runs)
        out['langs'][lang] = {'summary': summ, 'per_split': runs}
        print(json.dumps({lang: summ}, indent=1), flush=True)
        os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
        json.dump(out, open(a.out, 'w'), indent=1, ensure_ascii=False)
    print('wrote', a.out)
