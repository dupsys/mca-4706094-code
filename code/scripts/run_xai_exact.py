#!/usr/bin/env python3
"""Experiment E1 of the XAI plan: exact attributions on held-out queries.

For one language and one split it
  1. measures held-out P@1 of supervised Procrustes and CCA + Procrustes under
     the original (transductive) preprocessing of run_alignment_split and under
     the leakage-free preprocessing of make_embeddings_train, on the same split;
  2. computes, for every held-out query, the exact attribution of the gold-pair
     cosine to source n-gram features, and for every failed query the CSLS
     margin of the top-1 distractor split into lexical and hubness parts;
  3. checks that every attribution sums to its score;
  4. aggregates attribution mass by n-gram category (present / absent) for
     correct and failed queries, and lists the globally most important n-grams.

usage: run_xai_exact.py [--corpus flores|adage] [--lang yoruba] [--seed 0]
                        [--n-cca 10] -o runs/xai/<name>.json
"""
import argparse, json, os, sys, time, warnings
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
import numpy as np
from sklearn.cross_decomposition import CCA
from anisomorphism import load_flores200, load_yoruba_adages
from anisomorphism.alignment import make_embeddings, make_embeddings_train, split_indices
from anisomorphism.utils import normalise_ref, procrustes, csls, p1_subset
from anisomorphism import explain as ex

ROOT = os.path.join(HERE, '..', '..')
DUPS = [18, 19, 20, 21, 94, 98]          # duplicated adages (run_adage_dedup.py)


def load(corpus, lang):
    if corpus == 'flores':
        c = load_flores200('both', os.path.join(ROOT, 'data', 'flores200'))[lang]
        return c['src'], c['en']
    s, e = load_yoruba_adages(os.path.join(ROOT, 'data', 'yoruba_adages', 'Yoruba_adage.xlsx'))
    keep = [i for i in range(len(s)) if i not in DUPS]
    return [s[i] for i in keep], [e[i] for i in keep]


def transductive_p1(src, en, lang, tr, te, n_cca):
    """Procrustes and CCA exactly as in run_alignment_split (all-row statistics)."""
    X_raw, Z_raw, _, _, _ = make_embeddings(src, en, lang)
    Xn, _ = normalise_ref(X_raw.copy()); Zn, _ = normalise_ref(Z_raw.copy())
    W = procrustes(Xn[tr].T @ Zn[tr])
    p_proc = p1_subset(Xn @ W, Zn, te)
    cca = CCA(n_components=n_cca, max_iter=2000, tol=1e-6).fit(X_raw[tr], Z_raw[tr])
    P, Q = cca.transform(X_raw, Z_raw)
    P, _ = normalise_ref(P); Q, _ = normalise_ref(Q)
    Wc = procrustes(P[tr].T @ Q[tr])
    return p_proc, p1_subset(P @ Wc, Q, te)


def summarise(model, phis, raws, names, correct, margins):
    cats = np.array([ex.ngram_category(g) for g in names])
    labels = sorted(set(cats))
    def mass(rows):
        out = {}
        for c in labels:
            m = cats == c
            pres = [np.abs(p[m & ex.present_mask(r)]).sum() / (np.abs(p).sum() + 1e-300)
                    for p, r in rows]
            absn = [np.abs(p[m & ~ex.present_mask(r)]).sum() / (np.abs(p).sum() + 1e-300)
                    for p, r in rows]
            out[c] = {'present': float(np.mean(pres)) if rows else None,
                      'absent': float(np.mean(absn)) if rows else None}
        return out
    rows = list(zip(phis, raws))
    ok = [r for r, c in zip(rows, correct) if c]
    bad = [r for r, c in zip(rows, correct) if not c]
    imp = np.mean(np.abs(np.array(phis)), axis=0)
    pres_rate = np.mean(np.array([ex.present_mask(r) for r in raws]), axis=0)
    top = np.argsort(imp)[::-1][:20]
    hub = [m for m in margins if m is not None]
    return {'model': model, 'n_correct': len(ok), 'n_failed': len(bad),
            'n_features_by_category': {c: int((cats == c).sum()) for c in labels},
            'mass_correct': mass(ok), 'mass_failed': mass(bad),
            'top_features': [{'ngram': names[i], 'category': cats[i],
                              'mean_abs_phi': float(imp[i]),
                              'present_rate': float(pres_rate[i])} for i in top],
            'failures': {'n': len(hub),
                         'hubness_dominant': int(sum(m['hubness'] > m['lexical'] for m in hub)),
                         'mean_lexical': float(np.mean([m['lexical'] for m in hub])) if hub else None,
                         'mean_hubness': float(np.mean([m['hubness'] for m in hub])) if hub else None}}


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--corpus', choices=['flores', 'adage'], default='flores')
    ap.add_argument('--lang', default='yoruba')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n-cca', type=int, default=10)
    ap.add_argument('-o', '--out', required=True)
    a = ap.parse_args()

    t0 = time.time()
    src, en = load(a.corpus, a.lang)
    N = len(src)
    tr, te = split_indices(N, a.seed)
    out = {'corpus': a.corpus, 'lang': a.lang, 'seed': a.seed, 'N': N,
           'n_train': len(tr), 'n_test': len(te), 'n_cca': a.n_cca}

    p_proc_old, p_cca_old = transductive_p1(src, en, a.lang, tr, te, a.n_cca)
    E = make_embeddings_train(src, en, a.lang, tr)
    X, Z, Xr, Zr = E['X'], E['Z'], E['X_raw'], E['Z_raw']
    names = list(E['vec_x'].get_feature_names_out())

    W = ex.fit_procrustes(X, Z, tr)
    fit = ex.fit_cca_procrustes(Xr, Zr, tr, n_comp=a.n_cca)
    S = {'procrustes': (X @ W) @ Z.T, 'cca': (fit['P'] @ fit['W']) @ fit['Q'].T}
    out['p1'] = {'procrustes': {'transductive': p_proc_old,
                                'train_only': p1_subset(X @ W, Z, te)},
                 'cca': {'transductive': p_cca_old,
                         'train_only': p1_subset(fit['P'] @ fit['W'], fit['Q'], te)}}

    max_err, summaries = 0.0, {}
    for model in ('procrustes', 'cca'):
        Sc = S[model]
        rT, rS = ex.csls_terms(Sc)
        csl = 2 * Sc - rT[:, None] - rS[None, :]
        phis, raws, correct, margins = [], [], [], []
        for q in te:
            if model == 'procrustes':
                phi, _, s = ex.procrustes_attribution(X[q], Z[q], W)
                err = abs(phi.sum() - s)
            else:
                r = ex.cca_attribution(fit, Xr[q], Zr[q])
                phi, s = r['phi'], r['score']
                err = abs(phi.sum() + r['phi_bias'] - s)
            max_err = max(max_err, err, abs(s - Sc[q, q]))
            top1 = int(np.argmax(csl[q]))
            phis.append(phi); raws.append(Xr[q]); correct.append(top1 == q)
            margins.append(None if top1 == q else ex.csls_margin(Sc, q, q, top1, rS=rS))
        assert abs(np.mean(correct) - out['p1'][model]['train_only']) < 1e-12
        summaries[model] = summarise(model, phis, raws, names, correct, margins)
    out['max_identity_error'] = max_err
    out['xai'] = summaries
    out['seconds'] = time.time() - t0

    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    json.dump(out, open(a.out, 'w'), indent=1, ensure_ascii=False)
    print(f"{a.corpus}/{a.lang} seed {a.seed}  N={N} n_test={len(te)}")
    for m in ('procrustes', 'cca'):
        p = out['p1'][m]
        print(f"  {m:<10} held-out P@1  transductive {100*p['transductive']:.2f}%  "
              f"train-only {100*p['train_only']:.2f}%")
    print(f"  max |sum(phi) - score| = {max_err:.1e}   time {out['seconds']:.0f}s")
    print('wrote', a.out)
