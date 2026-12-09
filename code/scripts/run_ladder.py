#!/usr/bin/env python3
"""Supervision ladder on FLORES-200 (paper Section VI-G, Table IX).

The retrieval pool is held fixed at 200 held-out pairs while only the number of
gold training pairs varies, so P@1 is comparable across rungs. A plain 80/20
split cannot answer the question: it shrinks the candidate pool along with N.

Reproduces: the held-out collapse is a corpus-size effect (CCA improves 9-29x),
but supervised Procrustes leads at every rung for every language.

Writes to runs/ by default. results/ holds the reference values behind the
paper and is read-only; pass -o results/... deliberately to replace them.
"""
import argparse, json, os, sys, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from anisomorphism import LANGS, load_flores200, supervision_ladder

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('-k', '--repeats', type=int, default=30)
    ap.add_argument('--pool', type=int, default=200)
    ap.add_argument('--rungs', nargs='*', type=int, default=[94, 200, 400, 800, 1600])
    ap.add_argument('-o', '--out', default='runs/flores_ladder.json')
    a = ap.parse_args()

    res = supervision_ladder(load_flores200('both'), LANGS, rungs=tuple(a.rungs),
                             pool_size=a.pool, K=a.repeats)
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    json.dump({'pool': a.pool, 'K': a.repeats, 'rungs': a.rungs, 'results': res},
              open(a.out, 'w'), indent=2)
    print(f'pool={a.pool} (chance {100/a.pool:.2f}%), K={a.repeats}\n')
    for l, rows in res.items():
        print(f'  {l.upper()}')
        print(f'    {"n_train":>8}{"CCA":>9}{"CCA train":>11}{"Procrustes":>12}')
        for n, r in rows.items():
            print(f'    {n:>8}{100*r["cca"]:>9.2f}{100*r["cca_train"]:>11.2f}'
                  f'{100*r["procrustes"]:>12.2f}')
    print(f'\nwrote {a.out}')
