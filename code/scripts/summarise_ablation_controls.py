#!/usr/bin/env python3
"""Summarise run_ablation_controls.py (+ run_ablation_controls_xl.py) over splits.

For each language, model, k and control: per split, d = P@1(control) - P@1(top)
(positive = removing the attributed n-grams costs more than removing the control set),
the corrected resampled t interval over splits, and a Holm-adjusted p over all
language x model x k tests of the same control. For the random control also: the mean
empirical percentile of P@1(top) within the 100 random draws of each split (0 = top
removal worse than every random draw).

usage: summarise_ablation_controls.py [--runs runs_d1000] -o summary.json
"""
import argparse, glob, json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
from scipy import stats

LANGS = ['yoruba', 'isizulu', 'hausa', 'amharic', 'swahili', 'igbo']
MODELS = ('procrustes', 'ridge')
CONTROLS = ('random', 'match_df', 'match_mag', 'match_len', 'match_xcorr', 'match_mi', 'freq')


def corrected_t(v, n_tr, n_te):
    v = np.asarray(v, float); K = len(v)
    m, s2 = float(v.mean()), float(v.var(ddof=1))
    se = np.sqrt((1.0 / K + n_te / n_tr) * s2)
    t = stats.t.ppf(0.975, K - 1)
    p = float(2 * stats.t.sf(abs(m / se), K - 1)) if se > 0 else 1.0
    return m, [m - t * se, m + t * se], p


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty_like(p); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def load(root, lang):
    main = {int(re.search(r'_s(\d+)\.json$', f).group(1)): json.load(open(f))
            for f in glob.glob(os.path.join(root, 'xai', 'ablation_controls', f'flores_{lang}_s*.json'))}
    xl = {int(re.search(r'_s(\d+)\.json$', f).group(1)): json.load(open(f))
          for f in glob.glob(os.path.join(root, 'xai', 'ablation_controls_xl', f'flores_{lang}_s*.json'))}
    return main, xl


def control_values(r, rx, k, m, c):
    t = r['topk'][k]
    if c == 'random':
        return float(np.mean([x[m] for x in t['random']]))
    if c == 'freq':
        return float(t['freq'][m])
    if c in t:
        return float(np.mean(t[c][m]))
    if rx is not None and c in rx['topk'][k]:
        return float(np.mean(rx['topk'][k][c][m]))
    return None


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--runs', default='runs_d1000')
    ap.add_argument('--min-splits', type=int, default=15)
    ap.add_argument('-o', '--out', required=True)
    a = ap.parse_args()
    root = os.path.join(HERE, '..', '..', a.runs)
    out, rows = {}, []
    for lang in LANGS:
        main, xl = load(root, lang)
        seeds = sorted(main)
        if len(seeds) < a.min_splits:
            continue
        r0 = main[seeds[0]]; n_tr, n_te = r0['n_train'], r0['n_test']
        out[lang] = {'K': len(seeds), 'xl_K': len([s for s in seeds if s in xl]), 'models': {}}
        for m in MODELS:
            base = np.array([main[s]['baseline'][m] for s in seeds])
            out[lang]['models'][m] = {'baseline': float(base.mean()), 'k': {}}
            for k in r0['topk']:
                top = np.array([main[s]['topk'][k]['top'][m] for s in seeds])
                row = {'top_minus_baseline': corrected_t(top - base, n_tr, n_te)}
                pct = [float(np.mean([x[m] < main[s]['topk'][k]['top'][m] for x in main[s]['topk'][k]['random']]))
                       for s in seeds]
                row['top_percentile_in_random'] = float(np.mean(pct))
                row['random_sd_mean'] = float(np.mean([np.std([x[m] for x in main[s]['topk'][k]['random']], ddof=1)
                                                       for s in seeds]))
                cov = {key: float(np.mean([main[s]['topk'][k]['covariates'][m][key] for s in seeds]))
                       for key in main[seeds[0]]['topk'][k]['covariates'][m]}
                row['covariates'] = cov
                for c in CONTROLS:
                    use = [s for s in seeds if control_values(main[s], xl.get(s), k, m, c) is not None]
                    if len(use) < a.min_splits:
                        continue
                    d = np.array([control_values(main[s], xl.get(s), k, m, c) - main[s]['topk'][k]['top'][m] for s in use])
                    mean, ci, p = corrected_t(d, n_tr, n_te)
                    row[c] = {'mean': mean, 'ci': ci, 'p': p, 'K': len(use)}
                    rows.append((lang, m, k, c, p))
                out[lang]['models'][m]['k'][k] = row
    # Holm per control family
    for c in CONTROLS:
        fam = [(l, m, k) for l, m, k, cc, _ in rows if cc == c]
        ps = [p for *_, cc, p in rows if cc == c]
        for (l, m, k), ph in zip(fam, holm(ps) if ps else []):
            out[l]['models'][m]['k'][k][c]['p_holm'] = float(ph)
            out[l]['models'][m]['k'][k][c]['holm_family_size'] = len(ps)
    json.dump(out, open(a.out, 'w'), indent=1)
    for l, v in out.items():
        for m in MODELS:
            for k, r in v['models'][m]['k'].items():
                line = f"{l:<8} {m:<10} k={k:<3} top-base {100*r['top_minus_baseline'][0]:+6.2f}  pct {r['top_percentile_in_random']:.2f}  "
                line += '  '.join(f"{c[6:] if c.startswith('match_') else c} {100*r[c]['mean']:+5.2f}" + ('*' if r[c].get('p_holm', 1) < 0.05 else ' ')
                                  for c in CONTROLS if c in r)
                print(line)
    print('wrote', a.out, '(* Holm-adjusted p < 0.05)')
