#!/usr/bin/env python3
"""Category ablation from run_ablation_controls.py: P@1 after removing every n-gram of a
category minus the mean over R_CAT random sets of the same size, per split; corrected
resampled t over splits; Holm over all category tests of one model (all languages).

usage: summarise_categories.py [--runs runs_d1000] -o out.json
"""
import argparse, glob, json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
from summarise_ablation_controls import corrected_t, holm, LANGS

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--runs', default='runs_d1000')
    ap.add_argument('-o', '--out', required=True)
    a = ap.parse_args()
    root = os.path.join(HERE, '..', '..', a.runs, 'xai', 'ablation_controls')
    out, fam = {}, {'procrustes': [], 'ridge': []}
    for lang in LANGS:
        runs = [json.load(open(f)) for f in glob.glob(os.path.join(root, f'flores_{lang}_s*.json'))]
        cats = sorted(set.intersection(*[set(r['categories']) for r in runs]))
        out[lang] = {}
        for c in cats:
            out[lang][c] = {'size': runs[0]['categories'][c]['size']}
            for m in ('procrustes', 'ridge'):
                d = np.array([r['categories'][c]['removed'][m] - np.mean([x[m] for x in r['categories'][c]['random']]) for r in runs])
                mean, ci, p = corrected_t(d, runs[0]['n_train'], runs[0]['n_test'])
                out[lang][c][m] = {'mean': mean, 'ci': ci, 'p': p}
                fam[m].append((lang, c, p))
    for m in fam:
        for (l, c, _), ph in zip(fam[m], holm([x[2] for x in fam[m]])):
            out[l][c][m]['p_holm'] = float(ph); out[l][c][m]['holm_family_size'] = len(fam[m])
    json.dump(out, open(a.out, 'w'), indent=1)
    for l, v in out.items():
        for c, x in v.items():
            print(f"{l:<8} {c:<15} size {x['size']:4d}  " + '  '.join(
                f"{m[:5]} {100*x[m]['mean']:+6.2f} [{100*x[m]['ci'][0]:+.2f},{100*x[m]['ci'][1]:+.2f}] p={x[m]['p']:.2g} holm={x[m]['p_holm']:.2g}"
                for m in ('procrustes', 'ridge')))
    print('wrote', a.out, 'Holm family sizes', {m: len(v) for m, v in fam.items()})
