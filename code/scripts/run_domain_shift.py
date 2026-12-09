#!/usr/bin/env python3
"""Domain-shift test: attributions ranked on FLORES-200, ablation tested on NTREX-128
(Revision V2; reviewers 1, 2 #3).

FLORES-200 (Wikipedia-style text) supplies the training rows of each split; NTREX-128
(news, newstest2019 English sources and their professional translations; 1997 pairs,
CC BY-SA 4.0; data/ntrex128/) is never used for fitting. Per FLORES split s:

  1. vocabulary, IDF, centring, the Procrustes rotation and ridge CCA (the split's
     validation-selected setting) are fitted on the FLORES training rows only;
  2. NTREX sentences are vectorised with the FLORES vocabulary and mapped with the
     FLORES-fitted models; retrieval is within the NTREX pool (N = 1997, CSLS k = 5);
  3. the top-k source n-grams by mean |phi| on the FLORES training pairs, and R random
     k-sets, are removed and every model refitted on FLORES; held-out P@1 is recorded
     on FLORES (as before) and on NTREX.

Uncertainty is reported two ways, because they answer different questions:
  split-to-split  variation over the 15 FLORES training subsets (NTREX fixed): what a
                  different training draw would give on this test corpus
  corpus          a bootstrap over NTREX query sentences (B resamples) of the per-query
                  differences averaged over splits: what a different sample of news
                  sentences would give

usage: TFIDF_DIM=1000 RUNS=runs_d1000 run_domain_shift.py --lang yoruba --seed 0 -o out.json
"""
import argparse, json, os, sys, time, warnings
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
sys.path.insert(0, HERE)
import numpy as np

ROOT = os.path.join(HERE, '..', '..')
NTREX_CODES = {'yoruba': 'yor', 'isizulu': 'zul', 'hausa': 'hau', 'amharic': 'amh', 'swahili': 'swa', 'igbo': 'ibo'}
TOPK = [50, 100]
R_RANDOM = 30


def load_ntrex(lang):
    d = os.path.join(ROOT, 'data', 'ntrex128')
    src = [l.rstrip('\n') for l in open(os.path.join(d, f'newstest2019-ref.{NTREX_CODES[lang]}.txt'), encoding='utf-8')]
    en = [l.rstrip('\n') for l in open(os.path.join(d, 'newstest2019-src.eng.txt'), encoding='utf-8')]
    assert len(src) == len(en)
    keep = [i for i in range(len(en)) if src[i].strip() and en[i].strip()]
    return [src[i] for i in keep], [en[i] for i in keep]


def fit_and_score(Xf, Zf, Xn, Zn, tr, te, setting, drop):
    """Refit on FLORES training rows with source columns `drop` removed; per-query
    correctness on FLORES held-out rows and on all NTREX rows, for both models."""
    from anisomorphism.alignment import _row_unit
    from anisomorphism.utils import normalise_ref, csls
    from anisomorphism import explain as ex
    Xf, Xn = Xf.copy(), Xn.copy()
    if drop is not None and len(drop):
        Xf[:, drop] = 0.0; Xn[:, drop] = 0.0
    Xf, Xn = _row_unit(Xf), _row_unit(Xn)
    out = {}
    mx, mz = Xf[tr].mean(0), _row_unit(Zf[tr]).mean(0)
    X, _ = normalise_ref(Xf.copy(), mx); Z, _ = normalise_ref(Zf.copy(), mz)
    XN, _ = normalise_ref(Xn.copy(), mx); ZN, _ = normalise_ref(Zn.copy(), mz)
    W = ex.fit_procrustes(X, Z, tr)
    nN = len(XN)
    out['procrustes'] = {'flores': csls(X @ W, Z)[te].argmax(1) == te,
                         'ntrex': csls(XN @ W, ZN).argmax(1) == np.arange(nN)}
    fit = ex.fit_ridge_cca_procrustes(Xf, Zf, tr, *setting)
    cca = fit['cca']
    PN, _ = normalise_ref(cca.transform(Xn.copy()), fit['mu_p'])
    _, QN = cca.transform(Xn.copy(), Zn.copy())
    QN, _ = normalise_ref(QN, fit['mu_q'])
    out['ridge'] = {'flores': csls(fit['P'] @ fit['W'], fit['Q'])[te].argmax(1) == te,
                    'ntrex': csls(PN @ fit['W'], QN).argmax(1) == np.arange(nN)}
    return out


def run(lang, seed):
    from anisomorphism.alignment import make_embeddings_train, split_indices
    from anisomorphism import explain as ex
    from run_xai_exact import load
    from run_ridge_xai import ridge_setting
    src, en = load('flores', lang)
    nsrc, nen = load_ntrex(lang)
    tr, te = split_indices(len(src), seed)
    E = make_embeddings_train(src, en, lang, tr)
    vx, vz = E['vec_x'], E['vec_z']
    Xn = vx.transform(nsrc).toarray().astype(float); Zn = vz.transform(nen).toarray().astype(float)
    Xn /= np.linalg.norm(Xn, axis=1, keepdims=True) + 1e-10
    Zn /= np.linalg.norm(Zn, axis=1, keepdims=True) + 1e-10
    Xf, Zf = E['X_raw'], E['Z_raw']
    d = Xf.shape[1]
    setting, ref = ridge_setting(lang, seed)
    rng = np.random.default_rng(30_000 + seed)

    base = fit_and_score(Xf, Zf, Xn, Zn, tr, te, setting, None)
    assert abs(base['ridge']['flores'].mean() - ref) < 1e-12, (lang, seed, 'ridge FLORES P@1 does not reproduce')
    # importance on FLORES training pairs (as run_ablation_controls.py)
    W = ex.fit_procrustes(E['X'], E['Z'], tr)
    imp = {'procrustes': np.mean(np.abs(E['X'][tr] * (E['Z'][tr] @ W.T)), axis=0)}
    fit = ex.fit_ridge_cca_procrustes(Xf, Zf, tr, *setting)
    imp['ridge'] = np.mean([np.abs(ex.cca_attribution(fit, Xf[i], Zf[i])['phi']) for i in tr], axis=0)

    res = {'lang': lang, 'seed': seed, 'n_ntrex': len(nsrc), 'n_test': int(len(te)),
           'ntrex_oov_share': float(np.mean((Xn > 0).sum(1) == 0)),
           'ntrex_present_ngrams_mean': float((Xn > 0).sum(1).mean()),
           'flores_present_ngrams_mean': float((Xf[te] > 0).sum(1).mean()),
           'baseline': {m: {c: float(v.mean()) for c, v in base[m].items()} for m in base},
           'baseline_ntrex_correct': {m: base[m]['ntrex'].astype(int).tolist() for m in base},
           'topk': {}}
    for k in TOPK:
        rand = [rng.choice(d, size=k, replace=False) for _ in range(R_RANDOM)]
        rr = [fit_and_score(Xf, Zf, Xn, Zn, tr, te, setting, A) for A in rand]
        row = {}
        for m in ('procrustes', 'ridge'):
            top = fit_and_score(Xf, Zf, Xn, Zn, tr, te, setting, np.argsort(-imp[m])[:k])[m]
            row[m] = {'top': {c: float(top[c].mean()) for c in top},
                      'random_mean': {c: float(np.mean([r[m][c].mean() for r in rr])) for c in top},
                      'random_draws': {c: [float(r[m][c].mean()) for r in rr] for c in top},
                      # per NTREX query: top correct minus mean random correct (for the corpus bootstrap)
                      'ntrex_query_diff': (top['ntrex'].astype(float)
                                           - np.mean([r[m]['ntrex'] for r in rr], axis=0)).round(6).tolist()}
        res['topk'][str(k)] = row
    return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--lang', required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('-o', '--out', required=True)
    a = ap.parse_args()
    t0 = time.time()
    r = run(a.lang, a.seed)
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    json.dump(r, open(a.out, 'w'))
    b = r['baseline']
    print(f"wrote {a.out}  P@1 FLORES/NTREX  procrustes {100*b['procrustes']['flores']:.1f}/{100*b['procrustes']['ntrex']:.1f}"
          f"  ridge {100*b['ridge']['flores']:.1f}/{100*b['ridge']['ntrex']:.1f}  ({time.time()-t0:.0f}s)")
