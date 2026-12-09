#!/usr/bin/env python3
"""Merge per-split outputs of run_xai_ablation.py or run_reg_sweep.py (--seeds) into the
layout the full run writes, summarised over all splits.

usage: merge_parts.py ablation|sweep <lang> <out.json> <part.json> [...]
"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
sys.path.insert(0, HERE)

if __name__ == '__main__':
    kind, lang, out, parts = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
    P = [json.load(open(p)) for p in parts]
    if kind == 'ablation':
        import run_xai_ablation as m
        runs = sorted([r for p in P for r in p['per_split']], key=lambda r: r['seed'])
        res = {'corpus': P[0]['corpus'], 'K': len(runs), 'repeats': P[0]['repeats'], 'topk': P[0]['topk'],
               'langs': {lang: {'N': P[0]['N'], 'n_train': runs[0]['n_train'], 'n_test': runs[0]['n_test'],
                                'category_sizes_split0': runs[0]['category_sizes'],
                                'strip_changed_char_frac': runs[0]['strip_changed_char_frac'],
                                'summary': m.summarise(runs), 'per_split': runs}}}
    else:
        import run_reg_sweep as m
        runs = sorted([r for p in P for r in p['langs'][lang]['per_split']], key=lambda r: r['seed'])
        res = {k: v for k, v in P[0].items() if k not in ('langs', 'part')}
        res['K'] = len(runs)
        res['langs'] = {lang: {'summary': m.summarise(runs), 'per_split': runs}}
    assert [r['seed'] for r in runs] == list(range(len(runs))), [r['seed'] for r in runs]
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    json.dump(res, open(out, 'w'), indent=1, ensure_ascii=False)
    print('wrote', out, 'K =', len(runs))
