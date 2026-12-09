#!/usr/bin/env python3
"""Sensitivity check for duplicated adages (Reviewer 2, Concern 3).

Six adages occur twice in Yoruba_adage.xlsx: rows 10/18, 11/19, 12/20, 13/21,
58/94 and 88/98 (0-based). Two rows are treated as the same adage when their Yoruba or
their English text agrees after lower-casing and removing punctuation (rows 10/18
differ only in "realise"/"realize"; in rows 58/94 and 88/98 the English is the
same and the Yoruba differs in case, punctuation or spelling). This script removes
the second copy of each (N = 117 -> 111) and repeats
the held-out evaluation of Table 4 on the remaining pairs: the same methods,
80/20 protocol, K = 30 splits (seeds 0..29), corrected resampled t intervals,
and tuned CCA selected inside each split's training rows (run_cca_tuned.py).

It also counts, for the original N = 117 splits, how often a held-out query had
its duplicate copy in the training partition.

usage: run_adage_dedup.py <out.json>
"""
import importlib.util, json, os, sys, unicodedata, warnings
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
import numpy as np
from anisomorphism import load_original_corpora
from anisomorphism.alignment import run_alignment_split, make_embeddings

spec = importlib.util.spec_from_file_location('rct', os.path.join(HERE, 'run_cca_tuned.py'))
rct = importlib.util.module_from_spec(spec); spec.loader.exec_module(rct)

K = 30
METHODS = ['vecmap', 'muse', 'cayley', 'pca', 'sinkhorn', 'cca', 'procrustes']


def key(s):
    """Lower-case, drop punctuation (Unicode category P), collapse spaces."""
    s = ''.join(' ' if unicodedata.category(ch).startswith('P') else ch for ch in s.lower())
    return ' '.join(s.split())


def adage_groups(src, en):
    """Rows of the same adage: union of rows sharing a normalised Yoruba or English text."""
    parent = list(range(len(src)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    for side in (src, en):
        first = {}
        for i, s in enumerate(side):
            j = first.setdefault(key(s), i)
            parent[find(i)] = find(j)
    groups = {}
    for i in range(len(src)):
        groups.setdefault(find(i), []).append(i)
    return [g for g in groups.values()]


def leak_count(src, en, K):
    """Held-out queries whose identical copy is in the training rows (N = 117 splits)."""
    N = len(src)
    twin = {i: [j for j in g if j != i] for g in adage_groups(src, en) if len(g) > 1 for i in g}
    out = []
    for s in range(K):
        perm = np.random.default_rng(s).permutation(N)
        n_te = max(2, int(round(0.2 * N)))
        te, tr = set(perm[:n_te].tolist()), set(perm[n_te:].tolist())
        out.append(sum(1 for i in te if i in twin and any(j in tr for j in twin[i])))
    return out


if __name__ == '__main__':
    outp = sys.argv[1]
    c = load_original_corpora(os.path.join(HERE, '..', '..', 'data', 'yoruba_adages', 'Yoruba_adage.xlsx'))['yoruba']
    src, en = c['src'], c['en']
    groups = adage_groups(src, en)
    dups = sorted(i for g in groups for i in sorted(g)[1:])
    keep = [i for i in range(len(src)) if i not in set(dups)]
    assert dups == [18, 19, 20, 21, 94, 98], dups
    s2, e2 = [src[i] for i in keep], [en[i] for i in keep]
    leaks = leak_count(src, en, K)
    print(f'N {len(src)} -> {len(s2)}; removed rows {dups}; held-out queries with twin in train '
          f'(N=117 splits): total {sum(leaks)}, splits affected {sum(1 for x in leaks if x)}/{K}', flush=True)

    runs = [run_alignment_split(s2, e2, 'yoruba', seed=s) for s in range(K)]
    n_tr, n_te = runs[0]['n_train'], runs[0]['n_test']
    X_raw, Z_raw, _, _, N = make_embeddings(s2, e2, 'yoruba')
    tuned = [rct.run_split(X_raw, Z_raw, N, s) for s in range(K)]
    for r, t in zip(runs, tuned):
        assert abs(r['p1_procrustes_test'] - t['p1_procrustes_test']) < 1e-12

    agg = {'N': N, 'n_train': n_tr, 'n_test': n_te, 'K': K, 'removed_rows': dups,
           'leaks_N117': leaks, 'p1_cca_insample': runs[0]['p1_cca_insample'],
           'p1_oracle_insample': runs[0]['p1_oracle_insample'], 'methods': {}}
    vals = {m: np.array([r[f'p1_{m}_test'] for r in runs]) for m in METHODS}
    vals['cca_tuned'] = np.array([t['p1_cca_tuned_test'] for t in tuned])
    for m, v in vals.items():
        mean, ci, _ = rct.corrected_t(v, n_tr, n_te)
        agg['methods'][m] = {'mean': mean, 'sd': float(np.std(v, ddof=1)),
                             'ci': [max(0.0, ci[0]), ci[1]], 'per_split': v.tolist()}
    for m in ('cca_tuned', 'cca'):
        d = vals[m] - vals['procrustes']
        md, dci, dp = rct.corrected_t(d, n_tr, n_te)
        agg[f'paired_{m}_minus_procrustes'] = {'mean': md, 'ci': dci, 'p': dp,
            'ahead': int((d > 0).sum()), 'tied': int((d == 0).sum()), 'behind': int((d < 0).sum())}
    agg['p1_cca_train'] = float(np.mean([r['p1_cca_train'] for r in runs]))
    agg['p1_procrustes_train'] = float(np.mean([r['p1_procrustes_train'] for r in runs]))
    agg['tuned_testpicked'] = float(np.mean([t['p1_cca_testpicked'] for t in tuned]))

    json.dump(agg, open(outp, 'w'), indent=1)
    for m, r in agg['methods'].items():
        print(f'{m:<11} {100*r["mean"]:5.1f} ± {100*r["sd"]:4.1f}  CI [{100*r["ci"][0]:.1f}, {100*r["ci"][1]:.1f}]')
    for m in ('cca_tuned', 'cca'):
        p = agg[f'paired_{m}_minus_procrustes']
        print(f'paired {m} - proc {100*p["mean"]:+.1f} [{100*p["ci"][0]:+.1f}, {100*p["ci"][1]:+.1f}] p={p["p"]:.2f} '
              f'{p["ahead"]}/{p["tied"]}/{p["behind"]}')
    print('in-sample CCA %.1f oracle %.1f; train-row CCA %.1f Proc %.1f; tuned test-picked %.1f' % (
        100*agg['p1_cca_insample'], 100*agg['p1_oracle_insample'], 100*agg['p1_cca_train'],
        100*agg['p1_procrustes_train'], 100*agg['tuned_testpicked']))
    print('wrote', outp)
