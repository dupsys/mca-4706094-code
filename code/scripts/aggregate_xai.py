#!/usr/bin/env python3
"""Aggregate the per-split XAI outputs (E1, E6/E7) over splits and languages.

E1  (runs/xai/e1/flores_<lang>_s<k>.json): held-out P@1 under transductive and
    train-only preprocessing, with the paired difference (corrected resampled
    t); a check that the transductive values reproduce results/flores_main.json;
    the share of failures dominated by the hubness term; attribution mass by
    n-gram category for correct and failed queries.
E6/E7 (runs/xai/e6e7/flores_<lang>_s<k>.json): per model and explainer, the
    AOPC, Spearman correlation with the exact attribution and with occlusion,
    and the paired AOPC difference exact - explainer over splits.

usage: aggregate_xai.py -o runs/xai/summary.json
"""
import argparse, glob, json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
from run_xai_ablation import corrected_t

ROOT = os.path.join(HERE, '..', '..')
RUNS = os.environ.get('RUNS', 'runs')   # results root; runs_d1000 for the d = 1000 rerun
LANGS = ['yoruba', 'isizulu', 'hausa', 'amharic', 'swahili', 'igbo']


def files(sub, lang):
    fs = glob.glob(os.path.join(ROOT, RUNS, 'xai', sub, f'flores_{lang}_s*.json'))
    return sorted(fs, key=lambda f: int(re.search(r'_s(\d+)\.json$', f).group(1)))


def e1(lang, stored):
    runs = [json.load(open(f)) for f in files('e1', lang)]
    if not runs:
        return None
    n_tr, n_te = runs[0]['n_train'], runs[0]['n_test']
    out = {'K': len(runs), 'seeds': [r['seed'] for r in runs], 'n_train': n_tr, 'n_test': n_te,
           'max_identity_error': max(r['max_identity_error'] for r in runs)}
    for m in ('procrustes', 'cca'):
        a = np.array([r['p1'][m]['transductive'] for r in runs])
        b = np.array([r['p1'][m]['train_only'] for r in runs])
        mean, ci, p = corrected_t(b - a, n_tr, n_te)
        ref = stored.get(lang, {}).get(f'p1_{m}_test')
        out[m] = {'transductive': float(a.mean()), 'transductive_sd': float(a.std(ddof=1)),
                  'train_only': float(b.mean()), 'train_only_sd': float(b.std(ddof=1)),
                  'diff_train_only_minus_transductive': {'mean': mean, 'ci': ci, 'p': p},
                  'stored_flores_main': ref,
                  'reproduces_stored': (None if ref is None or len(runs) != 15
                                        else bool(abs(a.mean() - ref) < 1e-12))}
        x = [r['xai'][m] for r in runs]
        nf = sum(s['failures']['n'] for s in x)
        out[m]['failures'] = {'n': nf, 'hubness_dominant': sum(s['failures']['hubness_dominant'] for s in x)}
        out[m]['n_correct'] = sum(s['n_correct'] for s in x)
        mass = {}
        for lab in ('mass_correct', 'mass_failed'):
            w = np.array([s['n_correct' if lab == 'mass_correct' else 'n_failed'] for s in x], float)
            cats = sorted({c for s in x for c in s[lab]})
            mass[lab] = {}
            for c in cats:
                for part in ('present', 'absent'):
                    v = np.array([s[lab].get(c, {}).get(part) or 0.0 for s in x])
                    mass[lab].setdefault(c, {})[part] = float((v * w).sum() / w.sum()) if w.sum() else None
        out[m]['mass'] = mass
    return out


def e67(lang, sub='e6e7'):
    """E6/E7 summary over splits; sub is the run folder under <RUNS>/xai (e6e7,
    e6e7_ridge, or the *_l1off reruns with unregularised KernelSHAP)."""
    runs = [json.load(open(f)) for f in files(sub, lang)]
    if not runs:
        return None
    n_tr, n_te = runs[0]['n_train'], runs[0]['n_test']
    out = {'K': len(runs), 'n_queries_per_split': [len(r['queries']) for r in runs]}
    for m in runs[0]['models']:
        meths = [k for k in runs[0]['models'][m]['aggregate'] if isinstance(runs[0]['models'][m]['aggregate'][k], dict)]
        agg = {}
        for meth in meths:
            g = [r['models'][m]['aggregate'][meth] for r in runs]
            row = {'aopc': float(np.mean([x['aopc_mean'] for x in g])),
                   'median_rank_increase_after_5': float(np.mean([x['median_rank_increase_after_5'] for x in g]))}
            if 'spearman_vs_exact_mean' in g[0]:
                row['spearman_vs_exact'] = float(np.mean([x['spearman_vs_exact_mean'] for x in g]))
                row['spearman_vs_occlusion'] = float(np.mean([x['spearman_vs_occlusion_mean'] for x in g]))
                row['top5_overlap_exact'] = float(np.mean([x['top5_overlap_exact_mean'] for x in g]))
            if meth != 'exact':
                d = np.array([r['models'][m]['aggregate']['exact']['aopc_mean'] - x['aopc_mean']
                              for r, x in zip(runs, g)])
                mean, ci, p = corrected_t(d, n_tr, n_te)
                row['aopc_exact_minus_this'] = {'mean': mean, 'ci': ci, 'p': p}
            agg[meth] = row
        base = [r['models'][m]['aggregate'] for r in runs]
        out[m] = {'explainers': agg,
                  'gold_rank_before_median': float(np.mean([b['base_rank_median'] for b in base])),
                  'gold_top1_total': int(sum(b['base_top1'] for b in base))}
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('-o', '--out', default=os.path.join(ROOT, RUNS, 'xai', 'summary.json'))
    a = ap.parse_args()
    stored = json.load(open(os.path.join(ROOT, 'results', 'flores_main.json')))
    res = {'e1': {l: e1(l, stored) for l in LANGS}, 'e6e7': {l: e67(l) for l in LANGS}}
    json.dump(res, open(a.out, 'w'), indent=1)

    print('E1  held-out P@1 (%), mean over splits: transductive -> train-only  [paired diff, corrected t]')
    for l, r in res['e1'].items():
        if not r:
            print(f'  {l:<8} (no runs)'); continue
        for m in ('procrustes', 'cca'):
            x = r[m]; d = x['diff_train_only_minus_transductive']
            print(f"  {l:<8} {m:<10} K={r['K']:<2} {100*x['transductive']:5.2f} -> {100*x['train_only']:5.2f}"
                  f"  [{100*d['mean']:+.2f}, CI {100*d['ci'][0]:+.2f}..{100*d['ci'][1]:+.2f}, p={d['p']:.3f}]"
                  f"  stored {100*(x['stored_flores_main'] or float('nan')):5.2f} reproduces={x['reproduces_stored']}"
                  f"  hubness-dominant failures {x['failures']['hubness_dominant']}/{x['failures']['n']}")
    print('\nE6/E7  AOPC and Spearman with exact, mean over splits')
    for l, r in res['e6e7'].items():
        if not r:
            print(f'  {l:<8} (no runs)'); continue
        for m in ('procrustes', 'cca'):
            line = f"  {l:<8} {m:<10} K={r['K']:<2}"
            for meth, v in r[m]['explainers'].items():
                line += f"  {meth.split('_')[0]} {v['aopc']:.3f}"
                if 'spearman_vs_exact' in v and meth != 'exact':
                    line += f"/ρ{v['spearman_vs_exact']:.2f}"
            print(line)
    print('wrote', a.out)
