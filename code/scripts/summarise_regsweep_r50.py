#!/usr/bin/env python3
"""Summarise the V2 ridge sweep (run_reg_sweep.py --topk 50 --repeats 50).

Per language and setting: training and held-out P@1, and the excess loss
e = P@1(random 50, mean of 50 draws) - P@1(top 50) per split, with the corrected
resampled t interval over splits (the random sets are shared by all settings of a
split, so settings are compared on the same draws). Holm over settings x languages.
Each setting is classed as
  transfer        CI excludes 0 and Holm p < 0.05
  no transfer     CI lies within (-1, +1) points: effects larger than one point excluded
  inconclusive    otherwise (the CI still allows an effect of more than one point)
and, as paired contrasts, each setting against the tuned setting of the language
(the one with the highest mean held-out P@1 in the sweep) on the per-split excess loss.

usage: summarise_regsweep_r50.py [--runs runs_d1000] -o summary.json
"""
import argparse, glob, json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
from summarise_ablation_controls import corrected_t, holm, LANGS

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--runs', default='runs_d1000')
    ap.add_argument('--margin', type=float, default=0.01)
    ap.add_argument('-o', '--out', required=True)
    a = ap.parse_args()
    root = os.path.join(HERE, '..', '..', a.runs, 'xai', 'regsweep_r50')
    out, fam = {}, []
    for lang in LANGS:
        splits = []
        for f in glob.glob(os.path.join(root, f'flores_{lang}_s*.json')):
            splits += json.load(open(f))['langs'][lang]['per_split']
        splits.sort(key=lambda r: r['seed'])
        n_tr, n_te = splits[0]['n_train'], splits[0]['n_test']
        settings = list(splits[0]['settings'])
        o = {'K': len(splits), 'settings': {}}
        for st in settings:
            ex = np.array([r['settings'][st]['randk50'] - r['settings'][st]['top50'] for r in splits])
            mean, ci, p = corrected_t(ex, n_tr, n_te)
            o['settings'][st] = {'test': float(np.mean([r['settings'][st]['test'] for r in splits])),
                                 'train': float(np.mean([r['settings'][st]['train'] for r in splits])),
                                 'excess50': {'mean': mean, 'ci': ci, 'p': p},
                                 'random_draws': len(splits[0]['settings'][st].get('randk50_draws', []))}
            fam.append((lang, st, p))
        best = max((s for s in settings if s != 'procrustes'), key=lambda s: o['settings'][s]['test'])
        o['tuned'] = best
        eb = np.array([r['settings'][best]['randk50'] - r['settings'][best]['top50'] for r in splits])
        for st in settings:
            e = np.array([r['settings'][st]['randk50'] - r['settings'][st]['top50'] for r in splits])
            m, ci, p = corrected_t(e - eb, n_tr, n_te)
            o['settings'][st]['minus_tuned'] = {'mean': m, 'ci': ci, 'p': p}
        out[lang] = o
    for (l, st, _), ph in zip(fam, holm([x[2] for x in fam])):
        x = out[l]['settings'][st]['excess50']; x['p_holm'] = float(ph)
        lo, hi = x['ci']
        x['class'] = ('transfer' if lo > 0 and ph < 0.05 else
                      'no transfer' if lo > -a.margin and hi < a.margin else 'inconclusive')
    json.dump(out, open(a.out, 'w'), indent=1)
    for l, o in out.items():
        print(f'== {l} (tuned in sweep: {o["tuned"]})')
        for st, r in o['settings'].items():
            e = r['excess50']
            print(f"  {st:<26} train {100*r['train']:5.1f} test {100*r['test']:5.1f}  excess50 {100*e['mean']:+5.2f} "
                  f"[{100*e['ci'][0]:+.2f}, {100*e['ci'][1]:+.2f}] holm={e['p_holm']:.2g}  {e['class']}")
    print('wrote', a.out, f'(Holm family {len(fam)})')
