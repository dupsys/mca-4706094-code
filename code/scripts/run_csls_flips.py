#!/usr/bin/env python3
"""How often does CSLS change the retrieval outcome? (Revision V2, reviewer 3 #3)

The CSLS margin decomposition (paper Eq. 7) reports the share of failed queries
in which the hubness term outweighs the lexical term. That share does not show
how often CSLS actually changes which target is retrieved. This script measures
it directly: for every held-out query it compares the top-1 target under plain
cosine with the top-1 target under CSLS (k = 5), both over the full pool of N
targets, exactly as the paper's held-out evaluation retrieves.

Same splits (split_indices, seeds 0..K-1), train-only preprocessing and fitted
models as run_xai_exact.py (Procrustes, CCA-10) and run_ridge_xai.py (ridge CCA
at the setting selected on the split's inner validation rows). The CSLS
neighbourhood terms are computed as in utils.csls / explain.csls_terms, so the
CSLS top-1 of every held-out query is checked against the per-query outcomes
stored by run_cca_diagnosis.py (<RUNS>/diagnosis/flores_<lang>.json).

Per split and method:
  p1_cos, p1_csls        held-out P@1 under each ranking
  flips                  held-out queries whose top-1 target differs
  csls_fixes             cosine wrong, CSLS right
  csls_breaks            cosine right, CSLS wrong
  both_wrong_changed     both wrong, different distractors
Per language and method: summed counts over splits, and the mean difference
P@1(CSLS) - P@1(cosine) with a corrected resampled t interval (Nadeau-Bengio);
Holm correction over all language x method tests of one run.

usage: TFIDF_DIM=1000 RUNS=runs_d1000 run_csls_flips.py [--langs ...] [-k 15] [-j 6] -o out.json
"""
import argparse, json, os, sys, time, warnings
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
sys.path.insert(0, HERE)
import numpy as np

METHODS = ('procrustes', 'cca10', 'ridge')
MAX_MISMATCH = 2      # held-out queries per split (of 402)
ROOT = os.path.join(HERE, '..', '..')
RUNS = os.environ.get('RUNS', 'runs')


def holm(pvals):
    """Holm-adjusted p values, same order as the input."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def flip_counts(S, te, k=5):
    """Cosine vs CSLS top-1 for the held-out rows `te` of the N x N cosine matrix S."""
    from anisomorphism import explain as ex
    rT, rS = ex.csls_terms(S, k)
    csl = 2 * S - rT[:, None] - rS[None, :]
    top_cos = S[te].argmax(1)
    top_csls = csl[te].argmax(1)
    ok_cos, ok_csls = top_cos == te, top_csls == te
    changed = top_cos != top_csls
    return {'n_test': int(len(te)),
            'p1_cos': float(ok_cos.mean()), 'p1_csls': float(ok_csls.mean()),
            'flips': int(changed.sum()),
            'csls_fixes': int((~ok_cos & ok_csls).sum()),
            'csls_breaks': int((ok_cos & ~ok_csls).sum()),
            'both_wrong_changed': int((~ok_cos & ~ok_csls & changed).sum())}, ok_csls


def fit_scores(src, en, lang, seed):
    """Fit the three maps on the split's training rows (train-only preprocessing)
    and return the N x N cosine matrices (mapped source rows x target rows)."""
    from anisomorphism.alignment import make_embeddings_train, split_indices
    from anisomorphism import explain as ex
    from run_ridge_xai import ridge_setting
    tr, te = split_indices(len(src), seed)
    E = make_embeddings_train(src, en, lang, tr)
    X, Z, Xr, Zr = E['X'], E['Z'], E['X_raw'], E['Z_raw']
    W = ex.fit_procrustes(X, Z, tr)
    f10 = ex.fit_cca_procrustes(Xr, Zr, tr, n_comp=10)
    setting, _ = ridge_setting(lang, seed)
    fr = ex.fit_ridge_cca_procrustes(Xr, Zr, tr, *setting)
    S = {'procrustes': (X @ W) @ Z.T,
         'cca10': (f10['P'] @ f10['W']) @ f10['Q'].T,
         'ridge': (fr['P'] @ fr['W']) @ fr['Q'].T}
    return S, tr, te, setting


def run_split(src, en, lang, seed, ref):
    S, tr, te, setting = fit_scores(src, en, lang, seed)
    out = {'seed': seed, 'n_train': int(len(tr)), 'n_test': int(len(te)), 'ridge_setting': list(setting)}
    rq = ref['queries']
    assert rq['q'] == te.tolist(), (lang, seed, 'split mismatch')
    for m in METHODS:
        out[m], ok = flip_counts(S[m], te)
        # reproduce the published per-query CSLS outcomes exactly
        # (requires numpy < 1.25: later releases break ties differently in
        # TfidfVectorizer's max_features selection, which changes the vocabulary)
        # Exact agreement is not attainable everywhere. CCA-10 (scikit-learn's
        # iterative solver on near-singular blocks) changes with the BLAS thread
        # count; at d = 1000, X_tr^T Z_tr is rank-deficient (singular values
        # ~1e-18), so the Procrustes rotation is not unique on its null space and
        # a near-tied held-out query can flip with the SVD backend. Mismatches are
        # therefore recorded and reported; more than MAX_MISMATCH queries in a
        # split for Procrustes or ridge CCA means a real pipeline difference.
        n_diff = int((ok != np.asarray(rq[f'ok_{m}'], bool)).sum())
        out[m]['ref_mismatch'] = n_diff
        out[m]['ref_p1_csls'] = float(ref[m]['test'])
        if m != 'cca10':
            assert n_diff <= MAX_MISMATCH, (lang, seed, m, out[m]['p1_csls'], ref[m]['test'], n_diff)
    return out


def run_lang(args):
    lang, K = args
    os.environ.setdefault('OMP_NUM_THREADS', '4')
    from run_xai_exact import load
    ref = json.load(open(os.path.join(ROOT, RUNS, 'diagnosis', f'flores_{lang}.json')))['langs'][lang]['per_split']
    ref = {r['seed']: r for r in ref}
    src, en = load('flores', lang)
    t0, runs = time.time(), []
    for s in range(K):
        runs.append(run_split(src, en, lang, s, ref[s]))
        r = runs[-1]
        print(f"  {lang} s{s}  " + "  ".join(
            f"{m} cos {100*r[m]['p1_cos']:.1f} csls {100*r[m]['p1_csls']:.1f} flips {r[m]['flips']}"
            for m in METHODS) + f"  ({time.time()-t0:.0f}s)", flush=True)
    return lang, runs


def summarise(runs):
    from run_xai_ablation import corrected_t
    n_tr, n_te = runs[0]['n_train'], runs[0]['n_test']
    out = {}
    for m in METHODS:
        rows = [r[m] for r in runs]
        tot = {c: int(sum(x[c] for x in rows)) for c in
               ('n_test', 'flips', 'csls_fixes', 'csls_breaks', 'both_wrong_changed', 'ref_mismatch')}
        d = np.array([x['p1_csls'] - x['p1_cos'] for x in rows])
        mean, ci, p = corrected_t(d, n_tr, n_te)
        out[m] = {**tot,
                  'flip_rate': tot['flips'] / tot['n_test'],
                  'p1_cos': float(np.mean([x['p1_cos'] for x in rows])),
                  'p1_csls': float(np.mean([x['p1_csls'] for x in rows])),
                  'csls_minus_cos': {'mean': mean, 'ci': ci, 'p': p},
                  'splits_csls_better': int((d > 0).sum()), 'splits_csls_worse': int((d < 0).sum())}
    return out


if __name__ == '__main__':
    from anisomorphism import LANGS
    from anisomorphism.alignment import DIM
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--langs', nargs='*', default=LANGS)
    ap.add_argument('-k', '--splits', type=int, default=15)
    ap.add_argument('-j', '--jobs', type=int, default=6)
    ap.add_argument('-o', '--out', required=True)
    a = ap.parse_args()
    t0 = time.time()
    if a.jobs > 1:
        from multiprocessing import get_context
        with get_context('spawn').Pool(a.jobs) as pool:
            res = dict(pool.map(run_lang, [(l, a.splits) for l in a.langs]))
    else:
        res = dict(run_lang((l, a.splits)) for l in a.langs)
    out = {'d': DIM, 'K': a.splits, 'runs_root': RUNS, 'langs': {}}
    keys, ps = [], []
    for lang in a.langs:
        out['langs'][lang] = {'summary': summarise(res[lang]), 'per_split': res[lang]}
        for m in METHODS:
            keys.append((lang, m)); ps.append(out['langs'][lang]['summary'][m]['csls_minus_cos']['p'])
    for (lang, m), ph in zip(keys, holm(ps)):
        out['langs'][lang]['summary'][m]['csls_minus_cos']['p_holm'] = ph
    out['holm_family'] = f'{len(ps)} tests (languages x methods), d = {DIM}'
    out['seconds'] = time.time() - t0
    print(f"\n== d = {DIM}, K = {a.splits}: P@1 (%) cosine -> CSLS, flips / held-out queries")
    for lang in a.langs:
        for m in METHODS:
            s = out['langs'][lang]['summary'][m]; c = s['csls_minus_cos']
            print(f"  {lang:<8} {m:<10} {100*s['p1_cos']:5.1f} -> {100*s['p1_csls']:5.1f}  "
                  f"Δ {100*c['mean']:+5.2f} [{100*c['ci'][0]:+.2f}, {100*c['ci'][1]:+.2f}] p_holm={c['p_holm']:.2g}  "
                  f"flips {s['flips']}/{s['n_test']} ({100*s['flip_rate']:.1f}%)  "
                  f"fixes {s['csls_fixes']} breaks {s['csls_breaks']} both-wrong {s['both_wrong_changed']}  "
                  f"ref mismatch {s['ref_mismatch']}", flush=True)
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    json.dump(out, open(a.out, 'w'), indent=1)
    print('wrote', a.out)
