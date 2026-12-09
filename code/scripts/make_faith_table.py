#!/usr/bin/env python3
"""Rows of the faithfulness table (paper Table 5) from the E6/E7 runs, and a check
that a rerun reproduces the published occlusion and LIME values exactly.

usage: RUNS=runs_d1000 make_faith_table.py --new e6e7_l1off e6e7_ridge_l1off
                                           --old e6e7 e6e7_ridge -o summary.json
"""
import argparse, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
from aggregate_xai import e67, files, LANGS

NAMES = {'yoruba': "Yor\\`ub\\'a", 'isizulu': 'isiZulu', 'hausa': 'Hausa',
         'amharic': 'Amharic', 'swahili': 'Swahili', 'igbo': 'Igbo'}
MODEL_LAB = {'procrustes': 'Procrustes', 'cca': 'CCA-10', 'ridge': 'Ridge CCA'}


def per_split(sub, lang, model, meth, key):
    out = []
    for f in files(sub, lang):
        a = json.load(open(f))['models'][model]['aggregate']
        k = next((m for m in a if m.startswith(meth)), None)
        out.append(a[k][key])
    return np.array(out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--new', nargs=2, required=True, help='both-run folder, ridge-run folder')
    ap.add_argument('--old', nargs=2, default=None, help='published folders, for the reproduction check')
    ap.add_argument('-o', '--out', required=True)
    a = ap.parse_args()
    res, rows, check = {}, [], {}
    for lang in LANGS:
        both, ridge = e67(lang, a.new[0]), e67(lang, a.new[1])
        res[lang] = {'procrustes': both['procrustes'], 'cca': both['cca'], 'ridge': ridge['ridge']}
        for i, model in enumerate(('procrustes', 'cca', 'ridge')):
            ex = res[lang][model]['explainers']
            g = lambda prefix, k: next(v for m, v in ex.items() if m.startswith(prefix))[k]
            aopc = [g(m, 'aopc') for m in ('exact', 'occlusion', 'lime', 'kernelshap', 'random')]
            rho = [g(m, 'spearman_vs_exact') for m in ('occlusion', 'lime', 'kernelshap')]
            lab = NAMES[lang] if i == 0 else ''
            rows.append(f"{lab:<11}& {MODEL_LAB[model]:<10} & " + ' & '.join(f'{x:.3f}' for x in aopc)
                        + ' & ' + ' & '.join(f'{x:.2f}' for x in rho) + r' \\')
            if a.old:
                sub_new = a.new[0] if model != 'ridge' else a.new[1]
                sub_old = a.old[0] if model != 'ridge' else a.old[1]
                for meth in ('exact', 'occlusion', 'lime', 'random'):
                    for key in ('aopc_mean',) + (('spearman_vs_exact_mean',) if meth in ('occlusion', 'lime') else ()):
                        d = np.abs(per_split(sub_new, lang, model, meth, key) - per_split(sub_old, lang, model, meth, key)).max()
                        check[f'{lang}/{model}/{meth}/{key}'] = float(d)
    json.dump({'summary': res, 'reproduction_max_abs_diff': check}, open(a.out, 'w'), indent=1)
    print('\n'.join(rows))
    if check:
        worst = max(check.items(), key=lambda kv: kv[1])
        print(f'\nreproduction of occlusion / LIME / exact / random vs published: max abs diff {worst[1]:.2e} ({worst[0]})')
    print('wrote', a.out)
