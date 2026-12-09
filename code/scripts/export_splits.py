#!/usr/bin/env python3
"""Export (or check) the train/held-out split definitions used throughout the paper.

split_indices(N, seed) is deterministic; this writes the indices explicitly so that the
splits can be reused without the code (Revision V2, reviewers 2 #7, 3 #8):
  data/splits/flores200_K15.json   N = 2009, seeds 0..14, 1607 training / 402 held-out
  data/splits/proverbs_K30.json    N = 111 (deduplicated), seeds 0..29, 89 / 22
Row i refers to line i of the FLORES-200 dev+devtest concatenation (dev first), which
is the order of anisomorphism.load_flores200('both'), and to the deduplicated proverb
order of run_xai_exact.load('adage', ...).

usage: export_splits.py [--check]
"""
import argparse, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
OUT = os.path.join(HERE, '..', '..', 'data', 'splits')


def build():
    from anisomorphism.alignment import split_indices
    out = {}
    for name, N, K in (('flores200_K15', 2009, 15), ('proverbs_K30', 111, 30)):
        out[name] = {'N': N, 'K': K, 'splits': [
            {'seed': s, 'train': [int(i) for i in tr], 'held_out': [int(i) for i in te]}
            for s, (tr, te) in ((s, split_indices(N, s)) for s in range(K))]}
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--check', action='store_true', help='verify the stored files instead of writing them')
    a = ap.parse_args()
    built = build()
    os.makedirs(OUT, exist_ok=True)
    for name, obj in built.items():
        p = os.path.join(OUT, name + '.json')
        if a.check:
            assert json.load(open(p)) == obj, f'{p} differs from split_indices'
            print('ok', p)
        else:
            json.dump(obj, open(p, 'w'))
            s0 = obj['splits'][0]
            print('wrote', p, f"K={obj['K']} train/held-out {len(s0['train'])}/{len(s0['held_out'])}")
