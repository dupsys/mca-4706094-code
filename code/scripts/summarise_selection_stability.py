#!/usr/bin/env python3
"""Summarise run_ridge_selection_stability.py per language: how often the five inner
splits agree, how often repeated inner validation changes the published choice, the
held-out P@1 of both choices (paired, corrected resampled t), the held-out range of the
five settings with the best mean validation score, and the gap to the held-out optimum.

usage: summarise_selection_stability.py [--runs runs_d1000] -o out.json
"""
import argparse, collections, glob, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
from summarise_ablation_controls import corrected_t, LANGS

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--runs', default='runs_d1000')
    ap.add_argument('-o', '--out', required=True)
    a = ap.parse_args()
    out = {}
    for lang in LANGS:
        rs = [json.load(open(f)) for f in glob.glob(os.path.join(HERE, '..', '..', a.runs, 'diagnosis_stability', f'flores_{lang}_s*.json'))]
        modal = [collections.Counter(r['chosen_r']).most_common(1)[0][1] for r in rs]
        pub = np.array([r['test_published'] for r in rs]); rep = np.array([r['test_repeated'] for r in rs])
        m, ci, p = corrected_t(rep - pub, 1607, 402)
        out[lang] = {'K': len(rs),
                     'inner_agreement_mean': float(np.mean(modal)) / rs[0]['R_INNER'],
                     'splits_all_inner_agree': int(sum(x == rs[0]['R_INNER'] for x in modal)),
                     'changed_choice': int(sum(r['chosen_repeated'] != r['chosen_published'] for r in rs)),
                     'test_published': float(pub.mean()), 'test_repeated': float(rep.mean()),
                     'repeated_minus_published': {'mean': m, 'ci': ci, 'p': p},
                     'test_r_range_mean': float(np.mean([max(r['test_r']) - min(r['test_r']) for r in rs])),
                     'top5_range_mean': float(np.mean([r['top5_test_range'][1] - r['top5_test_range'][0] for r in rs])),
                     'oracle_gap_repeated': float(np.mean([r['oracle_test'] - r['test_repeated'] for r in rs])),
                     'chosen_settings': dict(collections.Counter(r['chosen_repeated'] for r in rs)),
                     'ref_val_max_diff': float(max(r.get('ref_val_max_diff', 0.0) for r in rs))}
        o = out[lang]
        print(f"{lang:<8} inner agreement {100*o['inner_agreement_mean']:.0f}% (all 5 agree in {o['splits_all_inner_agree']}/{o['K']})  "
              f"choice changed {o['changed_choice']}/{o['K']}  held-out {100*o['test_published']:.2f} -> {100*o['test_repeated']:.2f} "
              f"[{100*m:+.2f}, CI {100*ci[0]:+.2f}..{100*ci[1]:+.2f}, p={p:.2g}]  spread over inner choices {100*o['test_r_range_mean']:.2f}  "
              f"top-5 range {100*o['top5_range_mean']:.2f}  oracle gap {100*o['oracle_gap_repeated']:.2f}  ref diff {o['ref_val_max_diff']:.4f}")
    json.dump(out, open(a.out, 'w'), indent=1)
    print('wrote', a.out)
