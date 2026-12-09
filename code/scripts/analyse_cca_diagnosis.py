#!/usr/bin/env python3
"""Summary and error analysis of runs/diagnosis/flores_<lang>.json (run_cca_diagnosis.py).

Per language, pooled over the K splits' held-out queries:
  - mean held-out P@1 and paired corrected-t difference to Procrustes for every variant
  - contingency of per-query outcomes, Procrustes vs selected ridge CCA, with an
    exact McNemar test on the discordant counts (pooled over splits; queries recur
    across splits, so the p value is descriptive)
  - P@1 by quartile of source length (tokens) and of the number of present n-grams
    (quartile edges from all held-out queries of that language)

usage: analyse_cca_diagnosis.py [-o runs/diagnosis/summary.json]
"""
import argparse, json, os
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..', '..')
RUNS = os.environ.get('RUNS', 'runs')   # results root; runs_d1000 for the d = 1000 rerun
LANGS = ['yoruba', 'isizulu', 'hausa', 'amharic', 'swahili', 'igbo']
METHODS = ['procrustes', 'cca10', 'ridge']


def by_quartile(x, oks):
    edges = np.quantile(x, [0.25, 0.5, 0.75])
    b = np.searchsorted(edges, x, side='right')
    return {'edges': edges.tolist(),
            **{m: [float(ok[b == i].mean()) for i in range(4)] for m, ok in oks.items()},
            'n': [int((b == i).sum()) for i in range(4)]}


def main(out):
    res = {}
    for lang in LANGS:
        d = json.load(open(os.path.join(ROOT, RUNS, 'diagnosis', f'flores_{lang}.json')))['langs'][lang]
        runs = d['per_split']
        Q = {k: np.concatenate([r['queries'][k] for r in runs]) for k in runs[0]['queries']}
        oks = {m: Q[f'ok_{m}'].astype(bool) for m in METHODS}
        a, b = oks['procrustes'], oks['ridge']
        n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
        res[lang] = {
            'summary': d['summary'],
            'contingency_procrustes_vs_ridge': {
                'both': int((a & b).sum()), 'procrustes_only': n10, 'ridge_only': n01,
                'neither': int((~a & ~b).sum()),
                'mcnemar_p': float(stats.binomtest(min(n10, n01), n10 + n01).pvalue) if n10 + n01 else 1.0},
            'by_length': by_quartile(Q['n_tokens'], oks),
            'by_present': by_quartile(Q['n_present'], oks),
        }
        s = d['summary']
        print(f"{lang:<8} proc {100*s['procrustes']['mean']:5.2f}  cca10 {100*s['cca10']['mean']:5.2f}  "
              f"ridge {100*s['ridge_tuned']['mean']:5.2f} ({100*s['ridge_tuned']['minus_procrustes']['mean']:+.2f}, "
              f"p={s['ridge_tuned']['minus_procrustes']['p']:.2g}, ahead {s['ridge_tuned']['minus_procrustes']['ahead']}/15)  "
              f"k10 {100*s['ridge_k10_tuned']['mean']:5.2f}  k200 {100*s['ridge_k200_lam_tuned']['mean']:5.2f}  "
              f"plain {100*s['ridge_plain_tuned']['mean']:5.2f}  testpicked {100*s['ridge_testpicked']['mean']:5.2f}  "
              f"train P/C10/R {100*s['train']['procrustes']:.1f}/{100*s['train']['cca10']:.1f}/{100*s['train']['ridge']:.1f}")
        c = res[lang]['contingency_procrustes_vs_ridge']
        print(f"         both {c['both']}  proc-only {c['procrustes_only']}  ridge-only {c['ridge_only']}  "
              f"neither {c['neither']}  McNemar p={c['mcnemar_p']:.2g}")
        for key in ('by_length', 'by_present'):
            q = res[lang][key]
            print(f"         {key:<10} edges {np.round(q['edges'], 1).tolist()}  " + '  '.join(
                f"{m} " + '/'.join(f'{100*v:.1f}' for v in q[m]) for m in METHODS))
        print(f"         chosen {list(s['chosen_counts'].items())[:4]}")
    json.dump(res, open(out, 'w'), indent=1)
    print('wrote', out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('-o', '--out', default=os.path.join(ROOT, RUNS, 'diagnosis', 'summary.json'))
    main(ap.parse_args().out)
