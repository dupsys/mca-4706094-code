#!/usr/bin/env python3
"""FLORES-200 held-out evaluation (paper Section VI-G, Table X).

Reproduces: supervised Procrustes exceeds CCA for every language.

Writes to runs/ by default. results/ holds the reference values behind the
paper and is read-only; pass -o results/... deliberately to replace them.
"""
import argparse, json, os, sys, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from anisomorphism import LANGS, load_flores200, evaluate_with_splits

METHODS = ['vecmap', 'muse', 'cayley', 'pca', 'sinkhorn', 'cca', 'procrustes']

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('-k', '--splits', type=int, default=15)
    ap.add_argument('-o', '--out', default='runs/flores_main.json')
    ap.add_argument('--langs', nargs='*', default=LANGS)
    a = ap.parse_args()

    print(f'FLORES-200, N=2009 per language, K={a.splits} splits')
    print(f'random-choice baseline at a 2009-candidate pool: {100/2009:.3f}%\n')
    res = evaluate_with_splits(load_flores200('both'), a.langs, K=a.splits, test_frac=0.2)
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    json.dump(res, open(a.out, 'w'), indent=2)
    print(f'{"lang":<10}' + ''.join(f'{m[:8]:>9}' for m in METHODS))
    for l, v in res.items():
        print(f'  {l:<8}' + ''.join(f'{100*v[f"p1_{m}_test"]:>9.2f}' for m in METHODS))
    print(f'\nwrote {a.out}')
