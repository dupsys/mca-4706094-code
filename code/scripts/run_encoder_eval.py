#!/usr/bin/env python3
"""Train and held-out P@1 of TF-IDF against pretrained multilingual encoders.

Same 80/20 protocol as the XAI runs (split_indices, seeds 0..K-1). For every
split and every feature space, P@1 (CSLS, k = 5, full target pool of N) is
measured on the TRAINING rows (in-sample fit) and on the HELD-OUT rows:

  feature space   tfidf     200-d TF-IDF, vocabulary/IDF/centring fitted on train
                  labse     768-d LaBSE sentence embeddings (frozen)
                  afroxlmr  1024-d AfroXLMR-large-76L mean-pooled (frozen)
  map             identity  no mapping (encoders only: both sides share one space)
                  procrustes  orthogonal map fitted on the training pairs
                  cca       CCA (10 comp.) + Procrustes, fitted on training pairs
                  pca200+procrustes  encoders reduced to 200-d by a PCA fitted
                            on the training rows of each side, then Procrustes:
                            the dimension-matched control for TF-IDF

Centring uses the training-row mean only (normalise_ref), as in make_embeddings_train.
Encoder vs TF-IDF differences in held-out P@1 are summarised over splits with the
corrected resampled t interval.

usage: run_encoder_eval.py [--corpus flores|adage] [-k 15] -o runs/encoders/eval_flores_<lang>.json
"""
import argparse, json, os, sys, time, warnings
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
sys.path.insert(0, HERE)
import numpy as np
from anisomorphism import LANGS
from anisomorphism.alignment import make_embeddings_train, split_indices, _row_unit
from anisomorphism.utils import normalise_ref, p1_subset
from anisomorphism import explain as ex
from run_xai_exact import load
from run_xai_ablation import corrected_t
from embed_encoders import path

ENCODERS = ['labse', 'afroxlmr']


def centred(A, B, tr):
    """normalise_ref of both sides with training-row means."""
    X, _ = normalise_ref(A.copy(), _row_unit(A[tr]).mean(0))
    Z, _ = normalise_ref(B.copy(), _row_unit(B[tr]).mean(0))
    return X, Z


def pca_train(A, tr, k):
    mu = A[tr].mean(0)
    _, _, Vt = np.linalg.svd(A[tr] - mu, full_matrices=False)
    return (A - mu) @ Vt[:k].T


def p1(Xm, Z, tr, te):
    return {'train': p1_subset(Xm, Z, tr), 'test': p1_subset(Xm, Z, te)}


def evaluate(A, B, tr, te, identity):
    """P@1 on train and held-out rows for every map on raw features A (source), B (English)."""
    out = {}
    X, Z = centred(A, B, tr)
    if identity:
        out['identity'] = p1(X, Z, tr, te)
    W = ex.fit_procrustes(X, Z, tr)
    out['procrustes'] = p1(X @ W, Z, tr, te)
    fit = ex.fit_cca_procrustes(A, B, tr)
    out['cca'] = p1(fit['P'] @ fit['W'], fit['Q'], tr, te)
    return out


def run_split(lang, corpus, src, en, seed):
    N = len(src)
    tr, te = split_indices(N, seed)
    assert not set(tr) & set(te) and len(tr) + len(te) == N and len(te) == max(2, round(0.2 * N))
    res = {'seed': seed, 'n_train': int(len(tr)), 'n_test': int(len(te))}
    E = make_embeddings_train(src, en, lang, tr)
    res['tfidf'] = evaluate(E['X_raw'], E['Z_raw'], tr, te, identity=False)
    for enc in ENCODERS:
        A = np.load(path(enc, corpus, lang, 'src')).astype(float)
        B = np.load(path(enc, corpus, lang, 'en')).astype(float)
        assert A.shape[0] == B.shape[0] == N
        r = evaluate(A, B, tr, te, identity=True)
        k = min(200, len(tr) - 1)
        X, Z = centred(pca_train(A, tr, k), pca_train(B, tr, k), tr)
        r['pca200+procrustes'] = p1(X @ ex.fit_procrustes(X, Z, tr), Z, tr, te)
        res[enc] = r
    return res


def summarise(runs):
    n_tr, n_te = runs[0]['n_train'], runs[0]['n_test']
    out = {}
    for feat in ['tfidf'] + ENCODERS:
        out[feat] = {}
        for m in runs[0][feat]:
            row = {}
            for part in ('train', 'test'):
                v = np.array([r[feat][m][part] for r in runs])
                row[part] = {'mean': float(v.mean()), 'sd': float(v.std(ddof=1))}
            v = np.array([r[feat][m]['test'] for r in runs])
            ref = np.array([r['tfidf']['procrustes']['test'] for r in runs])
            if not (feat == 'tfidf' and m == 'procrustes'):
                mean, ci, p = corrected_t(v - ref, n_tr, n_te)
                row['test_minus_tfidf_procrustes'] = {'mean': mean, 'ci': ci, 'p': p}
            out[feat][m] = row
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--corpus', choices=['flores', 'adage'], default='flores')
    ap.add_argument('--langs', nargs='*', default=None)
    ap.add_argument('-k', '--splits', type=int, default=None)
    ap.add_argument('-o', '--out', required=True)
    a = ap.parse_args()
    langs = a.langs or (LANGS if a.corpus == 'flores' else ['yoruba'])
    K = a.splits or (15 if a.corpus == 'flores' else 30)

    out = {'corpus': a.corpus, 'K': K, 'encoders': ENCODERS, 'langs': {}}
    for lang in langs:
        t0 = time.time()
        src, en = load(a.corpus, lang)
        runs = []
        for s in range(K):
            runs.append(run_split(lang, a.corpus, src, en, s))
            print(f'  {lang} split {s} done ({time.time()-t0:.0f}s)', flush=True)
        summ = summarise(runs)
        out['langs'][lang] = {'N': len(src), 'n_train': runs[0]['n_train'], 'n_test': runs[0]['n_test'],
                              'summary': summ, 'per_split': runs}
        print(f"== {a.corpus}/{lang} N={len(src)} train/test {runs[0]['n_train']}/{runs[0]['n_test']} "
              f"K={K} ({time.time()-t0:.0f}s)   P@1 % train / held-out", flush=True)
        for feat, v in summ.items():
            for m, r in v.items():
                line = f"  {feat:<9} {m:<18} {100*r['train']['mean']:6.2f} / {100*r['test']['mean']:6.2f}"
                if 'test_minus_tfidf_procrustes' in r:
                    d = r['test_minus_tfidf_procrustes']
                    line += f"   vs tfidf {100*d['mean']:+6.2f} [{100*d['ci'][0]:+.2f}, {100*d['ci'][1]:+.2f}] p={d['p']:.3g}"
                print(line, flush=True)
        os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
        json.dump(out, open(a.out, 'w'), indent=1)
    print('wrote', a.out)
