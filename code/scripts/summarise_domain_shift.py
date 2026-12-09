#!/usr/bin/env python3
"""Summarise run_domain_shift.py: P@1 on FLORES-200 held-out rows and on NTREX-128, and
the excess loss from removing FLORES-attributed n-grams (random - top), with two kinds
of uncertainty (split-to-split: corrected resampled t over the 15 FLORES training
subsets; corpus: bootstrap over NTREX query sentences of the split-averaged per-query
difference, B resamples). Holm over language x model x k within each corpus.

usage: summarise_domain_shift.py [--runs runs_d1000] [-B 2000] -o summary.json
"""
import argparse, glob, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
from summarise_ablation_controls import corrected_t, holm, LANGS

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--runs', default='runs_d1000')
    ap.add_argument('-B', type=int, default=2000)
    ap.add_argument('-o', '--out', required=True)
    a = ap.parse_args()
    root = os.path.join(HERE, '..', '..', a.runs, 'domain_shift')
    rng = np.random.default_rng(0)
    out, fam = {}, {'flores': [], 'ntrex': [], 'ntrex_boot': []}
    for lang in LANGS:
        runs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(root, f'flores_{lang}_s*.json')))]
        n_tr = 1607; n_te = runs[0]['n_test']
        o = {'K': len(runs), 'n_ntrex': runs[0]['n_ntrex'],
             'ntrex_present_ngrams': float(np.mean([r['ntrex_present_ngrams_mean'] for r in runs])),
             'flores_present_ngrams': float(np.mean([r['flores_present_ngrams_mean'] for r in runs])), 'models': {}}
        for m in ('procrustes', 'ridge'):
            om = {c: float(np.mean([r['baseline'][m][c] for r in runs])) for c in ('flores', 'ntrex')}
            om['ntrex_sd'] = float(np.std([r['baseline'][m]['ntrex'] for r in runs], ddof=1))
            om['k'] = {}
            for k in runs[0]['topk']:
                row = {}
                for c in ('flores', 'ntrex'):
                    d = np.array([r['topk'][k][m]['random_mean'][c] - r['topk'][k][m]['top'][c] for r in runs])
                    mean, ci, p = corrected_t(d, n_tr, n_te if c == 'flores' else runs[0]['n_ntrex'])
                    row[c] = {'mean': mean, 'ci': ci, 'p': p}
                    fam[c].append((lang, m, k, p))
                q = -np.mean([r['topk'][k][m]['ntrex_query_diff'] for r in runs], axis=0)   # random - top per query
                boot = np.array([q[rng.integers(0, len(q), len(q))].mean() for _ in range(a.B)])
                pb = float(min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean())))
                row['ntrex_corpus_bootstrap'] = {'mean': float(q.mean()), 'ci': [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))], 'p': pb}
                fam['ntrex_boot'].append((lang, m, k, pb))
                om['k'][k] = row
            o['models'][m] = om
        out[lang] = o
    for c, key in (('flores', 'flores'), ('ntrex', 'ntrex'), ('ntrex_boot', 'ntrex_corpus_bootstrap')):
        for (l, m, k, _), ph in zip(fam[c], holm([x[3] for x in fam[c]])):
            out[l]['models'][m]['k'][k][key]['p_holm'] = float(ph)
    json.dump(out, open(a.out, 'w'), indent=1)
    for l, o in out.items():
        for m, om in o['models'].items():
            line = f"{l:<8} {m:<10} P@1 FLORES {100*om['flores']:5.1f}  NTREX {100*om['ntrex']:5.1f}"
            for k, r in om['k'].items():
                f, n, b = r['flores'], r['ntrex'], r['ntrex_corpus_bootstrap']
                line += (f" | k={k} excess FLORES {100*f['mean']:+.2f}{'*' if f['p_holm']<.05 else ' '}"
                         f" NTREX {100*n['mean']:+.2f} [{100*n['ci'][0]:+.2f},{100*n['ci'][1]:+.2f}]{'*' if n['p_holm']<.05 else ' '}"
                         f" boot [{100*b['ci'][0]:+.2f},{100*b['ci'][1]:+.2f}]{'*' if b['p_holm']<.05 else ' '}")
            print(line)
    print('wrote', a.out, '(* Holm p < 0.05)')
