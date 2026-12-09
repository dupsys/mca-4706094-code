#!/usr/bin/env python3
"""Held-out ablation tests for the XAI study (experiments E3/E4 of the plan).

Same 80/20 protocol as run_alignment_split (split_indices, seeds 0..K-1), with
the leakage-free preprocessing of make_embeddings_train: TF-IDF vocabulary,
IDF, centring, CCA and the Procrustes rotations are all fitted on the training
rows, and P@1 is scored on the held-out rows against the full target pool.

For each split, held-out P@1 of supervised Procrustes and CCA (10 comp.) +
Procrustes is measured for:

  baseline        all 200 source features
  cat:<c>         every source n-gram of category c removed
                  (categories from anisomorphism.explain.ngram_category)
  rand:<c>        the same number of randomly chosen source features removed
                  (mean of R repeats) -- the control for cat:<c>
  top<k>          the k source features with the largest mean |phi| on the
                  TRAINING pairs removed (each model ranks with its own phi)
  randk<k>        k random source features removed (mean of R repeats)
  strip           combining diacritics (Unicode Mn after NFD) removed from the
                  source text before TF-IDF, vocabulary refitted on train rows

A feature is removed by zeroing its column in the raw TF-IDF matrix and
re-normalising the rows, so the rotation stays square and orthogonal.

Differences from baseline and from the matched random control are summarised
over splits with the corrected resampled t interval (Nadeau & Bengio), as in
run_heldout_paired.py.

usage: run_xai_ablation.py [--corpus flores|adage] [--langs ...] [-k 15]
                           [--repeats 3] [--topk 10 20 50] -o runs/xai/<file>.json
"""
import argparse, json, os, sys, time, unicodedata, warnings
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
sys.path.insert(0, HERE)
import numpy as np
from scipy import stats
from anisomorphism import LANGS
from anisomorphism.alignment import make_embeddings_train, split_indices, _row_unit
from anisomorphism.utils import normalise_ref, p1_subset
from anisomorphism import explain as ex
from run_xai_exact import load


def corrected_t(v, n_train, n_test):
    """Mean, corrected resampled t 95% CI and two-sided p (H0: mean = 0)."""
    v = np.asarray(v, float)
    K = len(v)
    m, s2 = float(v.mean()), float(v.var(ddof=1))
    se = np.sqrt((1.0 / K + n_test / n_train) * s2)
    t = stats.t.ppf(0.975, K - 1)
    p = float(2 * stats.t.sf(abs(m / se), K - 1)) if se > 0 else 1.0
    return m, [m - t * se, m + t * se], p


def strip_diacritics(s):
    return unicodedata.normalize('NFC', ''.join(
        c for c in unicodedata.normalize('NFD', s) if unicodedata.category(c) != 'Mn'))


def evaluate(X_raw, Z_raw, tr, te, drop=None):
    """Held-out P@1 of Procrustes and CCA + Procrustes with source columns `drop` zeroed."""
    Xr = X_raw.copy()
    if drop is not None and len(drop):
        Xr[:, drop] = 0.0
    Xr = _row_unit(Xr)
    mu_x = Xr[tr].mean(0)
    mu_z = _row_unit(Z_raw[tr]).mean(0)
    X, _ = normalise_ref(Xr.copy(), mu_x)
    Z, _ = normalise_ref(Z_raw.copy(), mu_z)
    W = ex.fit_procrustes(X, Z, tr)
    out = {'procrustes': p1_subset(X @ W, Z, te)}
    fit = ex.fit_cca_procrustes(Xr, Z_raw, tr)
    out['cca'] = p1_subset(fit['P'] @ fit['W'], fit['Q'], te)
    return out, (X, Z, W, fit, Xr)


def train_importance(X, Z, W, fit, Xr, Z_raw, tr):
    """Mean |phi| over the training pairs, per model (no held-out row is used)."""
    imp_p = np.mean(np.abs(X[tr] * (Z[tr] @ W.T)), axis=0)      # phi_a = x_a (W z)_a
    imp_c = np.mean([np.abs(ex.cca_attribution(fit, Xr[i], Z_raw[i])['phi']) for i in tr], axis=0)
    return {'procrustes': imp_p, 'cca': imp_c}


def run_split(src, en, lang, seed, repeats, topk):
    N = len(src)
    tr, te = split_indices(N, seed)
    assert not set(tr) & set(te) and len(tr) + len(te) == N
    rng = np.random.default_rng(10_000 + seed)
    E = make_embeddings_train(src, en, lang, tr)
    names = list(E['vec_x'].get_feature_names_out())
    cats = np.array([ex.ngram_category(g) for g in names])
    d = len(names)
    res = {'seed': seed, 'n_train': int(len(tr)), 'n_test': int(len(te)), 'conds': {}}

    base, (X, Z, W, fit, Xr) = evaluate(E['X_raw'], E['Z_raw'], tr, te)
    res['conds']['baseline'] = base
    imp = train_importance(X, Z, W, fit, Xr, E['Z_raw'], tr)

    def rand_cond(k):
        runs = [evaluate(E['X_raw'], E['Z_raw'], tr, te,
                         rng.choice(d, size=k, replace=False))[0] for _ in range(repeats)]
        return {m: float(np.mean([r[m] for r in runs])) for m in ('procrustes', 'cca')}

    res['category_sizes'] = {c: int((cats == c).sum()) for c in sorted(set(cats))}
    for c, k in res['category_sizes'].items():
        if k == d:                       # removing every feature is not a test
            continue
        res['conds'][f'cat:{c}'] = evaluate(E['X_raw'], E['Z_raw'], tr, te, np.flatnonzero(cats == c))[0]
        res['conds'][f'rand:{c}'] = rand_cond(k)

    for k in topk:
        for m in ('procrustes', 'cca'):
            drop = np.argsort(-imp[m])[:k]
            res['conds'].setdefault(f'top{k}', {})[m] = evaluate(E['X_raw'], E['Z_raw'], tr, te, drop)[0][m]
        res['conds'][f'randk{k}'] = rand_cond(k)
    res['top_features'] = {m: [names[i] for i in np.argsort(-imp[m])[:10]] for m in imp}

    s2 = [strip_diacritics(s) for s in src]
    chars = sum(len(s) for s in src)
    res['strip_changed_char_frac'] = float(sum(
        len(unicodedata.normalize('NFD', s)) - len(unicodedata.normalize('NFD', t))
        for s, t in zip(src, s2)) / max(chars, 1))
    E2 = make_embeddings_train(s2, en, lang, tr)
    res['conds']['strip'] = evaluate(E2['X_raw'], E2['Z_raw'], tr, te)[0]
    return res


def summarise(runs):
    n_tr, n_te = runs[0]['n_train'], runs[0]['n_test']
    conds = runs[0]['conds'].keys()
    out = {}
    for c in conds:
        out[c] = {}
        for m in ('procrustes', 'cca'):
            v = np.array([r['conds'][c][m] for r in runs])
            row = {'mean': float(v.mean()), 'sd': float(v.std(ddof=1))}
            if c != 'baseline':
                b = np.array([r['conds']['baseline'][m] for r in runs])
                mean, ci, p = corrected_t(v - b, n_tr, n_te)
                row['minus_baseline'] = {'mean': mean, 'ci': ci, 'p': p}
                ctrl = ('rand:' + c[4:]) if c.startswith('cat:') else \
                       ('randk' + c[3:]) if c.startswith('top') else None
                if ctrl and ctrl in conds:
                    r_ = np.array([r['conds'][ctrl][m] for r in runs])
                    mean, ci, p = corrected_t(v - r_, n_tr, n_te)
                    row['minus_random_control'] = {'mean': mean, 'ci': ci, 'p': p}
            out[c][m] = row
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--corpus', choices=['flores', 'adage'], default='flores')
    ap.add_argument('--langs', nargs='*', default=LANGS)
    ap.add_argument('-k', '--splits', type=int, default=15)
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--topk', nargs='*', type=int, default=[10, 20, 50])
    ap.add_argument('--seeds', nargs='*', type=int, default=None, help='run only these splits')
    ap.add_argument('-o', '--out', required=True)
    a = ap.parse_args()

    out = {'corpus': a.corpus, 'K': a.splits, 'repeats': a.repeats, 'topk': a.topk, 'langs': {}}
    for lang in a.langs:
        t0 = time.time()
        src, en = load(a.corpus, lang)
        runs = [run_split(src, en, lang, s, a.repeats, a.topk) for s in (a.seeds if a.seeds is not None else range(a.splits))]
        if len(runs) < 2:                 # one split of a parallel run; merge_parts.py summarises
            json.dump({'part': True, 'corpus': a.corpus, 'K': a.splits, 'repeats': a.repeats, 'topk': a.topk,
                       'lang': lang, 'N': len(src), 'per_split': runs}, open(a.out, 'w'), ensure_ascii=False)
            continue
        summ = summarise(runs)
        out['langs'][lang] = {'N': len(src), 'n_train': runs[0]['n_train'], 'n_test': runs[0]['n_test'],
                              'category_sizes_split0': runs[0]['category_sizes'],
                              'strip_changed_char_frac': runs[0]['strip_changed_char_frac'],
                              'summary': summ, 'per_split': runs}
        print(f"== {lang}  N={len(src)} train/test {runs[0]['n_train']}/{runs[0]['n_test']}  "
              f"K={a.splits}  ({time.time()-t0:.0f}s)  diacritic chars stripped "
              f"{100*runs[0]['strip_changed_char_frac']:.1f}%", flush=True)
        for c, v in summ.items():
            line = f"  {c:<22}"
            for m in ('procrustes', 'cca'):
                r = v[m]
                line += f"  {m[:4]} {100*r['mean']:5.2f}"
                if 'minus_baseline' in r:
                    line += f" (Δbase {100*r['minus_baseline']['mean']:+5.2f}"
                    if 'minus_random_control' in r:
                        line += f", Δrand {100*r['minus_random_control']['mean']:+5.2f}"
                        line += f" p={r['minus_random_control']['p']:.3f}"
                    line += ')'
            print(line, flush=True)
        os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
        json.dump(out, open(a.out, 'w'), indent=1, ensure_ascii=False)
    print('wrote', a.out)
