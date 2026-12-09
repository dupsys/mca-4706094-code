#!/usr/bin/env python3
"""Experiments E6 (deletion faithfulness) and E7 (explainer comparison).

The explained quantity is the cosine between a held-out source sentence and its
gold English translation under a fitted model (supervised Procrustes or
CCA + Procrustes), computed through the full pipeline: raw TF-IDF row ->
normalise_ref with the training mean (-> CCA projection -> normalise_ref) ->
rotation. A feature is "removed" by setting its raw TF-IDF value to zero and
re-running the pipeline. Only n-grams present in the sentence can be removed,
so every explainer works over the present features of the query.

Explainers compared:
  exact      phi_a of anisomorphism.explain, restricted to present features
  occlusion  f(r) - f(r with feature a removed)
  kernelshap shap.KernelExplainer on the presence mask, baseline = all removed;
             l1_reg is set explicitly (--shap-l1-reg, default False = no feature
             selection). shap >= 0.47 defaults to num_features(10), which keeps ten
             nonzero values per query and caps rank agreement (run_matched_game.py)
  lime       lime.lime_base.LimeBase on random removal masks (LIME-text style)
  random     a random ordering (lower reference)

E7 reports Spearman correlation and top-5 overlap of each explainer with the
exact attribution and with occlusion. E6 removes the top-m features of each
ranking (m = 1..10) and reports the AOPC of the gold cosine and the mean gold
rank under CSLS against the full pool (r_S held at its unperturbed value; one
modified query among N changes r_S negligibly). Runtimes are recorded.

usage: run_xai_faithfulness.py [--corpus flores] [--lang yoruba] [--seed 0]
                               [--n-queries 50] [--model procrustes|cca|both]
                               -o runs/xai/<name>.json
"""
import argparse, json, os, sys, time, warnings
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
sys.path.insert(0, HERE)
import numpy as np
from scipy.stats import spearmanr
import shap
from lime.lime_base import LimeBase
from anisomorphism.alignment import make_embeddings_train, split_indices
from anisomorphism.utils import normalise_ref
from anisomorphism import explain as ex
from run_xai_exact import load

M_MAX = 10


def scorer(model, E, W, fit, t):
    """f(R): gold cosine for a batch of raw source rows R against target t."""
    if model == 'procrustes':
        target = W @ E['Z'][t]
        def f(R):
            V, _ = normalise_ref(np.atleast_2d(R).copy(), E['mu_x'])
            return V @ target
        def query_vec(r):
            return normalise_ref(r[None].copy(), E['mu_x'])[0][0] @ W
        T = E['Z']
    else:
        cca, Wc = fit['cca'], fit['W']
        target = Wc @ fit['Q'][t]
        def proj(R):
            V, _ = normalise_ref(cca.transform(np.atleast_2d(R).copy()), fit['mu_p'])
            return V
        def f(R):
            return proj(R) @ target
        def query_vec(r):
            return proj(r[None])[0] @ Wc
        T = fit['Q']
    return f, query_vec, T


def explain_query(model, E, W, fit, q, rng, shap_ns, lime_ws, n_lime=1000, shap_reps=2, shap_l1=False):
    r = E['X_raw'][q]
    pres = np.flatnonzero(r > 0)
    p = len(pres)
    f, _, _ = scorer(model, E, W, fit, q)
    def f_mask(Mk):                        # presence masks over `pres`
        Mk = np.atleast_2d(Mk)
        R = np.repeat(r[None], len(Mk), axis=0)
        R[:, pres] *= Mk
        return f(R)
    out, times = {}, {}

    t0 = time.time()
    if model == 'procrustes':
        phi, _, _ = ex.procrustes_attribution(E['X'][q], E['Z'][q], W)
    else:
        phi = ex.cca_attribution(fit, E['X_raw'][q], E['Z_raw'][q])['phi']
    out['exact'] = phi[pres]; times['exact'] = time.time() - t0

    t0 = time.time()
    full = f_mask(np.ones(p))[0]
    occ = np.empty(p)
    Mk = np.ones((p, p)) - np.eye(p)
    occ[:] = full - f_mask(Mk)
    out['occlusion'] = occ; times['occlusion'] = time.time() - t0

    # KernelSHAP at several sample budgets; 'auto' is shap's default 2p + 2048.
    # Each budget is run twice with different seeds: the agreement of the two
    # runs measures sampling noise directly, independently of the exact phi.
    ke = shap.KernelExplainer(f_mask, np.zeros((1, p)))
    selfcorr = {}
    for ns in shap_ns:
        name = f'kernelshap_{ns}'
        runs = []
        for rep in range(shap_reps):
            np.random.seed(1000 * rep + q)      # shap samples coalitions with np.random
            t0 = time.time()
            runs.append(np.asarray(ke.shap_values(
                np.ones(p), nsamples=ns if ns == 'auto' else int(ns), l1_reg=shap_l1,
                silent=True)).ravel())
            if rep == 0:
                times[name] = time.time() - t0
        out[name] = runs[0]
        selfcorr[name] = (float(spearmanr(runs[0], runs[1]).correlation)
                          if p > 2 and len(runs) > 1 else None)

    # LIME-text style: remove a random number of features; distance = fraction
    # removed. LIME's text default (cosine distance x 100, width 25) corresponds
    # to width 0.25 here. One neighbourhood is shared by all widths.
    Mk = np.ones((n_lime, p))
    for i in range(1, n_lime):
        k = rng.integers(1, p + 1)
        Mk[i, rng.choice(p, size=k, replace=False)] = 0
    y = f_mask(Mk)
    dist = 1.0 - Mk.sum(1) / p
    for w in lime_ws:
        name = f'lime_{w:g}'
        t0 = time.time()
        lb = LimeBase(kernel_fn=lambda d, w=w: np.sqrt(np.exp(-(d ** 2) / w ** 2)), random_state=0)
        _, expl, _, _ = lb.explain_instance_with_data(Mk, y[:, None], dist, 0, p,
                                                      feature_selection='none')
        lw = np.zeros(p)
        for j, wt in expl:
            lw[j] = wt
        out[name] = lw; times[name] = time.time() - t0

    out['random'] = rng.permutation(p).astype(float)
    return pres, out, times, f_mask, full, selfcorr


def deletion(f_mask, full, order, p, query_vec_of_mask, T, rS, gold):
    drops, ranks = [], []
    for m in range(1, min(M_MAX, p) + 1):
        Mk = np.ones(p); Mk[order[:m]] = 0
        drops.append(float(full - f_mask(Mk)[0]))
        v = query_vec_of_mask(Mk)
        s = 2 * (T @ v) - rS
        ranks.append(int((s > s[gold]).sum()) + 1)
    return drops, ranks


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--corpus', choices=['flores', 'adage'], default='flores')
    ap.add_argument('--lang', default='yoruba')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n-queries', type=int, default=50, help='0 = every held-out query')
    ap.add_argument('--model', choices=['procrustes', 'cca', 'both', 'ridge'], default='both',
                    help="ridge: ridge CCA + Procrustes with the split's validation-selected "
                         "setting from runs/diagnosis (run_ridge_xai.ridge_setting)")
    ap.add_argument('--shap-nsamples', nargs='*', default=['auto', '5000', '20000'],
                    help="KernelSHAP budgets; 'auto' = 2p + 2048")
    ap.add_argument('--lime-widths', nargs='*', type=float, default=[0.1, 0.25, 0.5, 1.0],
                    help='LIME kernel widths on the fraction-removed scale (0.25 = LIME text default)')
    ap.add_argument('--shap-l1-reg', default='false',
                    help="KernelSHAP l1_reg, set explicitly because shap's default changed: "
                         "'false' (no feature selection; default), 'num_features(10)' (the default "
                         "of shap >= 0.47, which the submitted version's Table used), 'auto', 'aic', ...")
    ap.add_argument('--shap-repeats', type=int, default=2,
                    help='KernelSHAP runs per budget; 2 also measures run-to-run agreement')
    ap.add_argument('-o', '--out', required=True)
    a = ap.parse_args()
    shap_l1 = False if a.shap_l1_reg.lower() in ('false', '0', 'none') else a.shap_l1_reg

    src, en = load(a.corpus, a.lang)
    N = len(src)
    tr, te = split_indices(N, a.seed)
    E = make_embeddings_train(src, en, a.lang, tr)
    W = ex.fit_procrustes(E['X'], E['Z'], tr)
    if a.model == 'ridge':
        from run_ridge_xai import ridge_setting
        setting, _ = ridge_setting(a.lang, a.seed)
        fit = ex.fit_ridge_cca_procrustes(E['X_raw'], E['Z_raw'], tr, *setting)
    else:
        fit = ex.fit_cca_procrustes(E['X_raw'], E['Z_raw'], tr)
    rng = np.random.default_rng(a.seed)
    # 80/20 protocol: every model is fitted on the training rows and only
    # held-out rows are explained.
    assert len(set(tr) & set(te)) == 0 and len(tr) + len(te) == N
    assert abs(len(te) - 0.2 * N) <= 1, (len(te), N)
    n_q = len(te) if a.n_queries <= 0 else min(a.n_queries, len(te))
    queries = np.sort(rng.choice(te, size=n_q, replace=False))
    assert set(queries) <= set(te)
    models = ['procrustes', 'cca'] if a.model == 'both' else [a.model]
    shap_names = [f'kernelshap_{n}' for n in a.shap_nsamples]
    lime_names = [f'lime_{w:g}' for w in a.lime_widths]
    methods = ['exact', 'occlusion'] + shap_names + lime_names + ['random']
    result = {'corpus': a.corpus, 'lang': a.lang, 'seed': a.seed, 'N': N,
              'n_train': int(len(tr)), 'n_test': int(len(te)),
              'queries': queries.tolist(), 'M_MAX': M_MAX,
              'shap_nsamples': a.shap_nsamples, 'shap_l1_reg': str(shap_l1),
              'lime_widths': a.lime_widths, 'models': {}}

    for model in models:
        if model == 'procrustes':
            S = (E['X'] @ W) @ E['Z'].T
        else:
            S = (fit['P'] @ fit['W']) @ fit['Q'].T
        _, rS = ex.csls_terms(S)
        rows = []
        for q in queries:
            pres, att, times, f_mask, full, selfcorr = explain_query(
                model, E, W, fit, int(q), rng, a.shap_nsamples, a.lime_widths,
                shap_reps=a.shap_repeats, shap_l1=shap_l1)
            p = len(pres)
            _, qv, T = scorer(model, E, W, fit, int(q))
            r = E['X_raw'][q]
            def qv_mask(Mk, r=r, pres=pres, qv=qv):
                rr = r.copy(); rr[pres] *= Mk
                return qv(rr)
            s0 = 2 * (T @ qv_mask(np.ones(p))) - rS          # gold rank before any deletion
            row = {'q': int(q), 'p': p, 'times': times, 'base_rank': int((s0 > s0[q]).sum()) + 1,
                   'shap_selfcorr': selfcorr, 'corr_exact': {}, 'corr_occlusion': {},
                   'top5_exact': {}, 'deletion': {}}
            for m in methods:
                v = att[m]
                if m != 'random':
                    row['corr_exact'][m] = float(spearmanr(v, att['exact']).correlation) if p > 2 else None
                    row['corr_occlusion'][m] = float(spearmanr(v, att['occlusion']).correlation) if p > 2 else None
                    k = min(5, p)
                    row['top5_exact'][m] = len(set(np.argsort(-v)[:k]) & set(np.argsort(-att['exact'])[:k])) / k
                order = np.argsort(-v)
                drops, ranks = deletion(f_mask, full, order, p, qv_mask, T, rS, int(q))
                row['deletion'][m] = {'drops': drops, 'ranks': ranks}
            rows.append(row)
        base = np.array([r['base_rank'] for r in rows])
        agg = {'n_queries': len(rows), 'mean_present_features': float(np.mean([r['p'] for r in rows])),
               'base_rank_median': float(np.median(base)), 'base_rank_mean': float(base.mean()),
               'base_top1': int((base == 1).sum())}
        for m in methods:
            aopc = [np.mean(r['deletion'][m]['drops']) for r in rows]
            rk1 = [r['deletion'][m]['ranks'][0] for r in rows]
            rk5 = [r['deletion'][m]['ranks'][min(4, len(r['deletion'][m]['ranks']) - 1)] for r in rows]
            agg[m] = {'aopc_mean': float(np.mean(aopc)), 'aopc_sd': float(np.std(aopc, ddof=1)),
                      'median_gold_rank_after_1': float(np.median(rk1)),
                      'median_gold_rank_after_5': float(np.median(rk5)),
                      'median_rank_increase_after_5': float(np.median(np.array(rk5) - base)),
                      'seconds_per_query': float(np.mean([r['times'].get(m, 0.0) for r in rows]))}
            if m != 'random':
                ce = [r['corr_exact'][m] for r in rows if r['corr_exact'][m] is not None]
                co = [r['corr_occlusion'][m] for r in rows if r['corr_occlusion'][m] is not None]
                agg[m].update({'spearman_vs_exact_mean': float(np.nanmean(ce)),
                               'spearman_vs_occlusion_mean': float(np.nanmean(co)),
                               'top5_overlap_exact_mean': float(np.mean([r['top5_exact'][m] for r in rows]))})
            if m in shap_names:
                sc = [r['shap_selfcorr'][m] for r in rows if r['shap_selfcorr'][m] is not None]
                if sc:
                    agg[m]['spearman_two_runs_mean'] = float(np.nanmean(sc))
        result['models'][model] = {'aggregate': agg, 'per_query': rows}
        print(f'== {model}  ({len(rows)} queries, mean present features {agg["mean_present_features"]:.1f}; '
              f'gold rank before deletion: median {agg["base_rank_median"]:.0f}, '
              f'mean {agg["base_rank_mean"]:.0f}, top-1 {agg["base_top1"]})')
        for m in methods:
            g = agg[m]
            extra = '' if m == 'random' else (f"  rho(exact) {g['spearman_vs_exact_mean']:+.2f}"
                                              f"  rho(occl) {g['spearman_vs_occlusion_mean']:+.2f}"
                                              f"  top5 {g['top5_overlap_exact_mean']:.2f}")
            if 'spearman_two_runs_mean' in g:
                extra += f"  rho(run1,run2) {g['spearman_two_runs_mean']:+.2f}"
            print(f"  {m:<16} AOPC {g['aopc_mean']:.4f}  rank@5 {g['median_gold_rank_after_5']:.0f}"
                  f" (+{g['median_rank_increase_after_5']:.0f})  {g['seconds_per_query']:.3f}s/q{extra}",
                  flush=True)

    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    json.dump(result, open(a.out, 'w'), indent=1)
    print('wrote', a.out)
