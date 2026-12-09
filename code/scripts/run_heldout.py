#!/usr/bin/env python3
"""Held-out evaluation on the original corpora (paper Section VI-A, Table VIII).

Reproduces: CCA falls from 94.9% in-sample to ~4.5% held-out on the Yoruba
adage benchmark, and no method is separated from any other on held-out data.

Writes to runs/ by default. results/ holds the reference values behind the
paper and is read-only; pass -o results/... deliberately to replace them.
"""
import argparse, json, os, sys, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import numpy as np
from anisomorphism import LANGS, load_original_corpora, evaluate_with_splits

METHODS = ['vecmap', 'muse', 'cayley', 'pca', 'sinkhorn', 'cca', 'procrustes']

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('-k', '--splits', type=int, default=30)
    ap.add_argument('-o', '--out', default='runs/results_split.json')
    ap.add_argument('--langs', nargs='*', default=LANGS)
    a = ap.parse_args()

    res = evaluate_with_splits(load_original_corpora(), a.langs, K=a.splits, test_frac=0.2)
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    json.dump(res, open(a.out, 'w'), indent=2)

    print(f'\n{"lang":<10}{"N":>5}{"n_te":>6} |' + ''.join(f'{m[:8]:>9}' for m in METHODS)
          + f'{"CCA in-s":>10}{"Orac in-s":>10}')
    for l, v in res.items():
        print(f'  {l:<8}{v["N"]:>5}{v["n_test"]:>6} |'
              + ''.join(f'{100*v[f"p1_{m}_test"]:>9.2f}' for m in METHODS)
              + f'{100*v["p1_cca_insample"]:>10.2f}{100*v["p1_oracle_insample"]:>10.2f}')
    print(f'\nwrote {a.out}')
