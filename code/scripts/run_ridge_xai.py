#!/usr/bin/env python3
"""Exact attributions (E1) and held-out ablation (E3/E4) for ridge CCA + Procrustes.

Ridge CCA is used with the setting (k, lambda, weighting) that run_cca_diagnosis.py
selected for each split on validation rows drawn from the training rows
(runs/diagnosis/flores_<lang>.json). Same splits (split_indices, seeds 0..K-1),
train-only preprocessing and CSLS scoring as run_xai_exact.py and
run_xai_ablation.py, so the results sit beside those for Procrustes and the
10-component CCA.

Per split:
  E1   held-out P@1 (checked against the diagnosis run), the exact attribution of
       every held-out gold cosine (checked to sum to the score), the CSLS margin of
       every failure split into lexical and hubness parts, and attribution mass by
       n-gram category, present and absent (run_xai_exact.summarise).
  E3/4 held-out P@1 after removing every n-gram of one category, the top-k n-grams
       by mean |phi| on the TRAINING pairs, or as many random n-grams (same random
       draws as run_xai_ablation.py), and after stripping diacritics from the text.
       The ridge setting is held at the split's selected value; CCA, centring and
       the rotation are refitted on the training rows after every removal.

usage: run_ridge_xai.py [--langs ...] [-k 15] [--repeats 3] [--topk 10 20 50]
                        -o runs/xai/ridge/flores_<lang>.json
"""
import argparse, json, os, sys, time, unicodedata, warnings
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
sys.path.insert(0, HERE)
import numpy as np
from anisomorphism import LANGS
from anisomorphism.alignment import make_embeddings_train, split_indices, _row_unit
from anisomorphism.utils import p1_subset
from anisomorphism import explain as ex
from run_xai_exact import load, summarise as summarise_e1
from run_xai_ablation import corrected_t, strip_diacritics

ROOT = os.path.join(HERE, '..', '..')
RUNS = os.environ.get('RUNS', 'runs')   # results root; runs_d1000 for the d = 1000 rerun
_SETTINGS = {}


def ridge_setting(lang, seed):
    """(k, lam, weight) selected on validation rows for this split by run_cca_diagnosis.py."""
    if lang not in _SETTINGS:
        d = json.load(open(os.path.join(ROOT, RUNS, 'diagnosis', f'flores_{lang}.json')))
        _SETTINGS[lang] = {r['seed']: (r['ridge']['chosen'], r['ridge']['test'])
                           for r in d['langs'][lang]['per_split']}
    g, test = _SETTINGS[lang][seed]
    k, lam, w = g.split('|')
    return (int(k), float(lam), w), test


def fit_ridge(X_raw, Z_raw, tr, setting):
    return ex.fit_ridge_cca_procrustes(X_raw, Z_raw, tr, *setting)


def evaluate(X_raw, Z_raw, tr, te, setting, drop=None):
    """Held-out P@1 of ridge CCA + Procrustes with source columns `drop` zeroed."""
    Xr = X_raw.copy()
    if drop is not None and len(drop):
        Xr[:, drop] = 0.0
    Xr = _row_unit(Xr)                   # as run_xai_ablation.evaluate
    fit = fit_ridge(Xr, Z_raw, tr, setting)
    return p1_subset(fit['P'] @ fit['W'], fit['Q'], te), fit, Xr


def run_split(src, en, lang, seed, repeats, topk):
    N = len(src)
    tr, te = split_indices(N, seed)
    setting, test_ref = ridge_setting(lang, seed)
    E = make_embeddings_train(src, en, lang, tr)
    Xr, Zr = E['X_raw'], E['Z_raw']
    names = list(E['vec_x'].get_feature_names_out())
    res = {'seed': seed, 'n_train': int(len(tr)), 'n_test': int(len(te)),
           'setting': list(setting)}

    # ── E1: exact attributions on held-out queries ───────────────────────────
    fit = fit_ridge(Xr, Zr, tr, setting)
    Sc = (fit['P'] @ fit['W']) @ fit['Q'].T
    rT, rS = ex.csls_terms(Sc)
    csl = 2 * Sc - rT[:, None] - rS[None, :]
    p_te = float(np.mean(csl[te].argmax(1) == te))
    assert abs(p_te - test_ref) < 1e-12, (lang, seed, p_te, test_ref)
    res['p1'] = {'test': p_te, 'train': float(np.mean(csl[tr].argmax(1) == tr))}
    phis, raws, correct, margins, max_err = [], [], [], [], 0.0
    for q in te:
        a = ex.cca_attribution(fit, Xr[q], Zr[q])
        max_err = max(max_err, abs(a['phi'].sum() + a['phi_bias'] - a['score']),
                      abs(a['score'] - Sc[q, q]))
        top1 = int(np.argmax(csl[q]))
        phis.append(a['phi']); raws.append(Xr[q]); correct.append(top1 == q)
        margins.append(None if top1 == q else ex.csls_margin(Sc, q, q, top1, rS=rS))
    res['max_identity_error'] = max_err
    res['xai'] = summarise_e1('ridge', phis, raws, names, correct, margins)
    res['bias_share'] = float(np.mean([abs(ex.cca_attribution(fit, Xr[q], Zr[q])['phi_bias']) /
                                       (np.abs(p).sum() + 1e-300) for q, p in zip(te, phis)]))

    # ── E3/E4: held-out ablation ─────────────────────────────────────────────
    rng = np.random.default_rng(10_000 + seed)        # same draws as run_xai_ablation
    cats = np.array([ex.ngram_category(g) for g in names])
    d = len(names)
    conds = {'baseline': p_te}
    imp = np.mean([np.abs(ex.cca_attribution(fit, Xr[i], Zr[i])['phi']) for i in tr], axis=0)

    def rand_cond(k):
        return float(np.mean([evaluate(Xr, Zr, tr, te, setting, rng.choice(d, size=k, replace=False))[0]
                              for _ in range(repeats)]))

    res['category_sizes'] = {c: int((cats == c).sum()) for c in sorted(set(cats))}
    for c, k in res['category_sizes'].items():
        if k == d:
            continue
        conds[f'cat:{c}'] = evaluate(Xr, Zr, tr, te, setting, np.flatnonzero(cats == c))[0]
        conds[f'rand:{c}'] = rand_cond(k)
    for k in topk:
        conds[f'top{k}'] = evaluate(Xr, Zr, tr, te, setting, np.argsort(-imp)[:k])[0]
        conds[f'randk{k}'] = rand_cond(k)
    res['top_features'] = [names[i] for i in np.argsort(-imp)[:10]]
    E2 = make_embeddings_train([strip_diacritics(s) for s in src], en, lang, tr)
    conds['strip'] = evaluate(E2['X_raw'], E2['Z_raw'], tr, te, setting)[0]
    res['conds'] = conds
    return res


def summarise(runs):
    n_tr, n_te = runs[0]['n_train'], runs[0]['n_test']
    out = {'p1_test': float(np.mean([r['p1']['test'] for r in runs])),
           'p1_train': float(np.mean([r['p1']['train'] for r in runs])),
           'max_identity_error': max(r['max_identity_error'] for r in runs),
           'bias_share': float(np.mean([r['bias_share'] for r in runs]))}
    x = [r['xai'] for r in runs]
    out['failures'] = {'n': sum(s['failures']['n'] for s in x),
                       'hubness_dominant': sum(s['failures']['hubness_dominant'] for s in x)}
    for lab, nk in (('mass_correct', 'n_correct'), ('mass_failed', 'n_failed')):
        w = np.array([s[nk] for s in x], float)
        cats = sorted({c for s in x for c in s[lab]})
        out[lab] = {c: {part: float((np.array([s[lab].get(c, {}).get(part) or 0.0 for s in x]) * w).sum()
                                    / w.sum()) if w.sum() else None
                        for part in ('present', 'absent')} for c in cats}
    out['absent_share'] = {lab: sum(v['absent'] or 0.0 for v in out[lab].values())
                           for lab in ('mass_correct', 'mass_failed')}
    conds = runs[0]['conds'].keys()
    b = np.array([r['conds']['baseline'] for r in runs])
    abl = {}
    for c in conds:
        v = np.array([r['conds'][c] for r in runs])
        row = {'mean': float(v.mean()), 'sd': float(v.std(ddof=1))}
        if c != 'baseline':
            m, ci, p = corrected_t(v - b, n_tr, n_te)
            row['minus_baseline'] = {'mean': m, 'ci': ci, 'p': p}
            ctrl = ('rand:' + c[4:]) if c.startswith('cat:') else ('randk' + c[3:]) if c.startswith('top') else None
            if ctrl in conds:
                m, ci, p = corrected_t(v - np.array([r['conds'][ctrl] for r in runs]), n_tr, n_te)
                row['minus_random_control'] = {'mean': m, 'ci': ci, 'p': p}
        abl[c] = row
    out['ablation'] = abl
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--langs', nargs='*', default=LANGS)
    ap.add_argument('-k', '--splits', type=int, default=15)
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--topk', nargs='*', type=int, default=[10, 20, 50])
    ap.add_argument('-o', '--out', required=True)
    a = ap.parse_args()
    out = {'K': a.splits, 'repeats': a.repeats, 'topk': a.topk, 'langs': {}}
    for lang in a.langs:
        t0 = time.time()
        src, en = load('flores', lang)
        runs = []
        for s in range(a.splits):
            runs.append(run_split(src, en, lang, s, a.repeats, a.topk))
            print(f"  {lang} s{s} {runs[-1]['setting']} P@1 {100*runs[-1]['p1']['test']:.2f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
        summ = summarise(runs)
        out['langs'][lang] = {'summary': summ, 'per_split': runs}
        f = summ['failures']
        print(f"== {lang}: held-out {100*summ['p1_test']:.2f} train {100*summ['p1_train']:.2f}  "
              f"max id err {summ['max_identity_error']:.1e}  hubness-dominant {f['hubness_dominant']}/{f['n']}  "
              f"absent share correct/failed {summ['absent_share']['mass_correct']:.3f}/"
              f"{summ['absent_share']['mass_failed']:.3f}", flush=True)
        for c, r in summ['ablation'].items():
            line = f"  {c:<22} {100*r['mean']:6.2f}"
            if 'minus_baseline' in r:
                line += f"  Δbase {100*r['minus_baseline']['mean']:+6.2f}"
            if 'minus_random_control' in r:
                q = r['minus_random_control']
                line += f"  Δrand {100*q['mean']:+6.2f} [{100*q['ci'][0]:+.2f}, {100*q['ci'][1]:+.2f}] p={q['p']:.3g}"
            print(line, flush=True)
        os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
        json.dump(out, open(a.out, 'w'), indent=1, ensure_ascii=False)
    print('wrote', a.out)
