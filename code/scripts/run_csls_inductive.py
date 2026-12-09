#!/usr/bin/env python3
"""Transductive vs strictly inductive CSLS neighbourhoods (Revision V2, reviewer 2 #4, reviewer 3 #3).

What the paper's CSLS (utils.csls, explain.csls_terms) uses
------------------------------------------------------------
For an N x N cosine matrix S between the mapped source rows (all N) and the
target rows (all N), with k = 5,

    CSLS(x_i, z_j) = 2 S_ij - r_T(x_i) - r_S(z_j)
    r_T(x_i) = mean of the k largest S_ij over all N targets j
    r_S(z_j) = mean of the k largest S_ij over all N mapped sources i

The candidate pool is all N targets. r_T(x_i) is constant across the candidates
of query i, so it never changes a ranking; only r_S matters. Because r_S(z_j)
ranges over all N source rows, it uses the 402 held-out source sentences: no
pair label, but unlabelled test covariates, so a held-out query's score depends
on the other held-out queries (and on itself).

Strictly inductive variant
--------------------------
r_S^ind(z_j) = mean of the k largest S_ij over the TRAINING source rows only.
Every quantity that scores a held-out query is then a function of the training
pairs, the query itself and the candidate pool, so each query is scored
independently of every other held-out sentence. The candidate pool stays all N
targets: it is the database being searched and defines the task (restricting it
would change task difficulty; see p1_subset).

Per split and method (same maps as run_csls_flips.fit_scores):
  p1_cos, p1_trans, p1_ind       held-out P@1 under cosine, transductive CSLS,
                                 inductive CSLS
  changed_ind_vs_trans           held-out queries whose top-1 differs between
                                 the two CSLS variants
  hub_dominant_trans / _ind      failed queries whose CSLS margin (Eq. 7) is
                                 dominated by the hubness term, under each variant
Per language and method: means, corrected resampled t intervals for
(inductive - transductive) and (inductive - cosine), Holm over language x method.

usage: TFIDF_DIM=1000 RUNS=runs_d1000 run_csls_inductive.py [--langs ...] [-k 15] [-j 6] -o out.json
"""
import argparse, json, os, sys, time, warnings
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
sys.path.insert(0, HERE)
import numpy as np

METHODS = ('procrustes', 'cca10', 'ridge')
K_NN = 5
ROOT = os.path.join(HERE, '..', '..')
RUNS = os.environ.get('RUNS', 'runs')


def r_source(S, rows, k=K_NN):
    """r_S(z_j): mean of the k largest cosines of target j with the source rows `rows`."""
    return np.mean(np.sort(S[rows], axis=0)[-k:, :], axis=0)


def evaluate(S, tr, te, k=K_NN):
    N = S.shape[0]
    rS_trans = r_source(S, np.arange(N), k)       # as utils.csls / explain.csls_terms
    rS_ind = r_source(S, tr, k)                   # training sources only
    # r_T over the candidate pool (the database): constant per query, kept so the
    # floating-point expression is the one of utils.csls and near-ties break alike
    rT = np.mean(np.sort(S[te], axis=1)[:, -k:], axis=1)
    top = {'cos': S[te].argmax(1),
           'trans': (2 * S[te] - rT[:, None] - rS_trans[None, :]).argmax(1),
           'ind': (2 * S[te] - rT[:, None] - rS_ind[None, :]).argmax(1)}
    ok = {v: t == te for v, t in top.items()}

    def hub_dominant(rS, t):
        n = 0
        for q, z1 in zip(te, t):
            if z1 != q:
                lex = 2.0 * (S[q, z1] - S[q, q])
                hub = -(rS[z1] - rS[q])
                n += hub > lex
        return int(n), int((t != te).sum())

    hd_t, nf_t = hub_dominant(rS_trans, top['trans'])
    hd_i, nf_i = hub_dominant(rS_ind, top['ind'])
    return {'n_test': int(len(te)),
            'p1_cos': float(ok['cos'].mean()), 'p1_trans': float(ok['trans'].mean()),
            'p1_ind': float(ok['ind'].mean()),
            'changed_ind_vs_trans': int((top['ind'] != top['trans']).sum()),
            'ind_fixes': int((~ok['trans'] & ok['ind']).sum()),
            'ind_breaks': int((ok['trans'] & ~ok['ind']).sum()),
            'hub_dominant_trans': hd_t, 'failed_trans': nf_t,
            'hub_dominant_ind': hd_i, 'failed_ind': nf_i}, ok['trans']


def run_lang(args):
    lang, K = args
    from run_xai_exact import load
    from run_csls_flips import fit_scores, MAX_MISMATCH
    ref = {r['seed']: r for r in json.load(open(os.path.join(
        ROOT, RUNS, 'diagnosis', f'flores_{lang}.json')))['langs'][lang]['per_split']}
    src, en = load('flores', lang)
    t0, runs = time.time(), []
    for s in range(K):
        S, tr, te, setting = fit_scores(src, en, lang, s)
        assert ref[s]['queries']['q'] == te.tolist()
        r = {'seed': s, 'n_train': int(len(tr)), 'n_test': int(len(te))}
        for m in METHODS:
            r[m], ok_trans = evaluate(S[m], tr, te)
            # the transductive variant must reproduce the published outcomes
            # (tolerance as in run_csls_flips: see the comment there)
            n_diff = int((ok_trans != np.asarray(ref[s]['queries'][f'ok_{m}'], bool)).sum())
            r[m]['ref_mismatch'] = n_diff
            if m != 'cca10':
                assert n_diff <= MAX_MISMATCH, (lang, s, m, n_diff)
        runs.append(r)
        print(f"  {lang} s{s}  " + "  ".join(
            f"{m} cos {100*r[m]['p1_cos']:.1f} trans {100*r[m]['p1_trans']:.1f} ind {100*r[m]['p1_ind']:.1f}"
            for m in METHODS) + f"  ({time.time()-t0:.0f}s)", flush=True)
    return lang, runs


def summarise(runs):
    from run_xai_ablation import corrected_t
    n_tr, n_te = runs[0]['n_train'], runs[0]['n_test']
    out = {}
    for m in METHODS:
        rows = [r[m] for r in runs]
        tot = {c: int(sum(x[c] for x in rows)) for c in
               ('n_test', 'changed_ind_vs_trans', 'ind_fixes', 'ind_breaks', 'hub_dominant_trans',
                'failed_trans', 'hub_dominant_ind', 'failed_ind', 'ref_mismatch')}
        o = {**tot, **{f'p1_{v}': float(np.mean([x[f'p1_{v}'] for x in rows])) for v in ('cos', 'trans', 'ind')}}
        for name, a, b in (('ind_minus_trans', 'ind', 'trans'), ('ind_minus_cos', 'ind', 'cos')):
            d = np.array([x[f'p1_{a}'] - x[f'p1_{b}'] for x in rows])
            mean, ci, p = corrected_t(d, n_tr, n_te)
            o[name] = {'mean': mean, 'ci': ci, 'p': p,
                       'splits_up': int((d > 0).sum()), 'splits_down': int((d < 0).sum())}
        o['hub_share_trans'] = tot['hub_dominant_trans'] / max(tot['failed_trans'], 1)
        o['hub_share_ind'] = tot['hub_dominant_ind'] / max(tot['failed_ind'], 1)
        out[m] = o
    return out


if __name__ == '__main__':
    from anisomorphism import LANGS
    from anisomorphism.alignment import DIM
    from run_csls_flips import holm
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
    out = {'d': DIM, 'K': a.splits, 'k_nn': K_NN, 'runs_root': RUNS, 'langs': {}}
    for lang in a.langs:
        out['langs'][lang] = {'summary': summarise(res[lang]), 'per_split': res[lang]}
    for key in ('ind_minus_trans', 'ind_minus_cos'):
        cells = [(l, m) for l in a.langs for m in METHODS]
        for (l, m), ph in zip(cells, holm([out['langs'][l]['summary'][m][key]['p'] for l, m in cells])):
            out['langs'][l]['summary'][m][key]['p_holm'] = ph
    out['holm_family'] = f'{len(a.langs) * len(METHODS)} tests per contrast (languages x methods), d = {DIM}'
    out['seconds'] = time.time() - t0
    print(f"\n== d = {DIM}, K = {a.splits}: held-out P@1 (%) cosine / transductive CSLS / inductive CSLS")
    for lang in a.langs:
        for m in METHODS:
            s = out['langs'][lang]['summary'][m]; c = s['ind_minus_trans']
            print(f"  {lang:<8} {m:<10} {100*s['p1_cos']:5.1f} / {100*s['p1_trans']:5.1f} / {100*s['p1_ind']:5.1f}  "
                  f"ind-trans {100*c['mean']:+5.2f} [{100*c['ci'][0]:+.2f}, {100*c['ci'][1]:+.2f}] "
                  f"p_holm={c['p_holm']:.2g} (+{c['splits_up']}/-{c['splits_down']})  "
                  f"changed {s['changed_ind_vs_trans']}/{s['n_test']} (fix {s['ind_fixes']} break {s['ind_breaks']})  "
                  f"hub share {100*s['hub_share_trans']:.1f}% -> {100*s['hub_share_ind']:.1f}%  "
                  f"ref mismatch {s['ref_mismatch']}", flush=True)
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    json.dump(out, open(a.out, 'w'), indent=1)
    print('wrote', a.out)
