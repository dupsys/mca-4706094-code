#!/usr/bin/env python3
"""Held-out evaluation with per-split scores (paper Tables 4 and 5, Section VI-A).

Same protocol as run_heldout.py (80/20, K=30 splits, seeds 0..K-1), but also
keeps every split's P@1 so that CCA can be compared with the matched
supervised Procrustes baseline split by split (Reviewer 1, Concern 3).

For each method it reports the mean and SD over splits, the 95% confidence
interval for the mean from the corrected resampled t statistic of Nadeau and
Bengio (variance inflated by 1/K + n_test/n_train; lower limit truncated at 0),
and the Wilson interval for one split at the count nearest the mean. For
CCA - Procrustes it reports the paired mean difference with the same corrected
interval and p-value, and the number of splits in which each method is ahead.

--corpus flores evaluates FLORES-200 (dev+devtest, N=2009 per language) instead.

Writes to runs/ by default; the output keeps the results_split.json layout, so
run_scm.py can read it with -i.
"""
import argparse, json, os, sys, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import numpy as np
from scipy import stats
from anisomorphism import LANGS, load_original_corpora, load_flores200
from anisomorphism.alignment import run_alignment_split
from anisomorphism.utils import wilson_ci

METHODS = ['vecmap', 'muse', 'cayley', 'pca', 'sinkhorn', 'cca', 'procrustes']


def corrected_t(v, n_train, n_test):
    """Mean, corrected-resampled-t 95% CI and two-sided p (H0: mean = 0)."""
    K = len(v)
    m, s2 = float(np.mean(v)), float(np.var(v, ddof=1))
    se = np.sqrt((1.0 / K + n_test / n_train) * s2)
    t = stats.t.ppf(0.975, K - 1)
    p = float(2 * stats.t.sf(abs(m / se), K - 1)) if se > 0 else 1.0
    return m, (m - t * se, m + t * se), p


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('-k', '--splits', type=int, default=30)
    ap.add_argument('-o', '--out', default='runs/results_split_paired.json')
    ap.add_argument('--langs', nargs='*', default=LANGS)
    ap.add_argument('--corpus', choices=['original', 'flores'], default='original',
                    help='original: Yoruba adages + generated corpora; flores: FLORES-200 dev+devtest')
    a = ap.parse_args()

    corpora = load_flores200('both') if a.corpus == 'flores' else load_original_corpora()
    out = {}
    for lang in a.langs:
        c = corpora[lang]
        runs = [run_alignment_split(c['src'], c['en'], lang, seed=s) for s in range(a.splits)]
        n_tr, n_te = runs[0]['n_train'], runs[0]['n_test']
        agg = {'lang': lang, 'N': runs[0]['N'], 'n_train': n_tr, 'n_test': n_te, 'K': a.splits,
               'aniso': runs[0]['aniso'],
               'p1_cca_insample': runs[0]['p1_cca_insample'],
               'p1_oracle_insample': runs[0]['p1_oracle_insample'],
               'p1_cca_train': float(np.mean([r['p1_cca_train'] for r in runs])),
               'p1_procrustes_train': float(np.mean([r['p1_procrustes_train'] for r in runs])),
               'per_split': {m: [r[f'p1_{m}_test'] for r in runs] for m in METHODS}}
        for m in METHODS:
            v = np.array(agg['per_split'][m])
            mean, (lo, hi), _ = corrected_t(v, n_tr, n_te)
            agg[f'p1_{m}_test'] = mean
            agg[f'sd_{m}_test'] = float(v.std(ddof=1))
            agg[f'ci_mean_{m}'] = [max(0.0, lo), hi]
            agg[f'ci_{m}'] = list(wilson_ci(int(round(mean * n_te)), n_te))
        d = np.array(agg['per_split']['cca']) - np.array(agg['per_split']['procrustes'])
        md, (dlo, dhi), dp = corrected_t(d, n_tr, n_te)
        agg['paired_cca_minus_procrustes'] = {
            'mean': md, 'ci': [dlo, dhi], 'p': dp,
            'cca_ahead': int((d > 0).sum()), 'tied': int((d == 0).sum()),
            'procrustes_ahead': int((d < 0).sum())}
        for k in ('orth_cayley', 'orth_muse', 'orth_cca', 'cca_mean_corr'):
            agg[k] = float(np.mean([r[k] for r in runs]))
        out[lang] = agg
        pr = agg['paired_cca_minus_procrustes']
        print(f'{lang:<9} CCA {100*agg["p1_cca_test"]:.1f}  Proc {100*agg["p1_procrustes_test"]:.1f}  '
              f'diff {100*pr["mean"]:+.1f} [{100*dlo:+.1f}, {100*dhi:+.1f}] p={dp:.3f}  '
              f'ahead {pr["cca_ahead"]}/{pr["tied"]}/{pr["procrustes_ahead"]}', flush=True)

    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    json.dump(out, open(a.out, 'w'), indent=2)
    print(f'wrote {a.out}')
