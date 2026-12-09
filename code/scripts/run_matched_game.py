#!/usr/bin/env python3
"""Matched-game explainer comparison (Revision V2; reviewers 2 #1, 3 #5; paper Section 3.5).

The faithfulness study (run_xai_faithfulness.py) compares occlusion, LIME and
KernelSHAP with the closed-form decomposition E1, which none of them estimates.
This script compares every explainer with a reference for the game it is run on.

Games, for one held-out query with present n-grams P and gold target t (all on
the gold-pair cosine, through the pipeline of run_xai_faithfulness.scorer):

  G_rem  the removal game (E2 of the paper): a coalition S of present n-grams
         keeps their raw TF-IDF values, the others are zeroed, and every
         normalisation is recomputed. Reference: permutation-sampling Shapley
         values with N_PERM antithetic permutations; reliability is reported as
         the Spearman correlation between the two halves of the permutations.
  G_add  the same removal with the normalisers frozen at their values for the
         full sentence. The game is additive, so its Shapley values are known
         exactly (and equal occlusion): every explainer should recover them.

Explainers, with the settings of the published run (KernelSHAP 20,000
coalitions, all-removed background; LIME text style, 1000 masks, width 0.25;
occlusion), are run on both games. KernelSHAP is run twice: unregularised
(l1_reg=False) and with l1_reg="num_features(10)", the default of shap >= 0.47
that the published run used, which returns 10 nonzero values per query. All are compared by Spearman correlation, top-5
overlap and relative L2 error with the matched reference, and with E1.

Fast evaluation. Up to the two normalisations, the pipeline is affine in the raw
row: the pre-normalisation vector of a coalition is q_S = b + sum_{a in S} C_a
(Procrustes: b = 0, C_a = r_a e_a; CCA: the standardised CCA projection). The
score needs only q.t, q.mu and |q|^2, which are accumulated along each
permutation (|q|^2 through the Gram matrix of the C_a). The evaluator is checked
against scorer() on random coalitions for every query.

usage: TFIDF_DIM=1000 RUNS=runs_d1000 run_matched_game.py [--langs ...] [--seeds 0 1 2]
                       [--n-queries 40] [--n-perm 4000] [-j 6] -o out.json
"""
import argparse, json, os, sys, time, warnings
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
sys.path.insert(0, HERE)
import numpy as np

EPS = 1e-10                    # as utils.normalise_ref
METHODS = ('procrustes', 'cca10', 'ridge')
ROOT = os.path.join(HERE, '..', '..')
RUNS = os.environ.get('RUNS', 'runs')
SHAP_NS = 20000
LIME_W, LIME_N = 0.25, 1000


# ── affine form of the pipeline for one query ────────────────────────────────
def affine_form(model, E, W, fit, q):
    """Return dict(b, C (p x k), mu, t, pres, s_full) for query q's gold pair."""
    r = E['X_raw'][q]
    pres = np.flatnonzero(r > 0)
    if model == 'procrustes':
        t_full = W @ E['Z'][q]
        mu = E['mu_x']
        # only the present coordinates carry nonzero C_a; absent ones are 0 in every coalition
        b = np.zeros(len(pres))
        C = np.diag(r[pres])
        # project mu and t onto the same coordinates; the absent coordinates
        # contribute only through mu (constant) -- handled via mu_rest below
        return {'b': b, 'C': C, 't': t_full[pres], 'mu': mu[pres],
                'mu_t_rest': float(np.delete(mu, pres) @ np.delete(t_full, pres)),
                'mu2_rest': float(np.delete(mu, pres) @ np.delete(mu, pres)),
                'pres': pres}
    cca, Wc = fit['cca'], fit['W']
    t_full = Wc @ fit['Q'][q]
    R = cca.x_rotations_
    m, sd = cca._x_mean, cca._x_std
    b = -(m / sd) @ R
    C = (r[pres] / sd[pres])[:, None] * R[pres]
    return {'b': b, 'C': C, 't': t_full, 'mu': fit['mu_p'], 'mu_t_rest': 0.0, 'mu2_rest': 0.0,
            'pres': pres}


class Game:
    """Gold-cosine coalition values from the affine form (renormalising or frozen)."""
    def __init__(self, af):
        self.af = af
        C, b, t, mu = af['C'], af['b'], af['t'], af['mu']
        self.Ct, self.Cmu, self.Cb = C @ t, C @ mu, C @ b
        self.G = C @ C.T
        self.bt, self.bmu, self.bb = float(b @ t), float(b @ mu), float(b @ b)
        self.mut = float(mu @ t) + af['mu_t_rest']
        self.mu2 = float(mu @ mu) + af['mu2_rest']
        self.p = C.shape[0]
        full = np.ones((1, self.p))
        A, B, Q = self.scalars(full)
        self.n1_full = np.sqrt(Q[0]) + EPS
        self.n2_full = self._n2(A, B, Q)[0]

    def scalars(self, M):
        """q.t, q.mu, |q|^2 for coalition masks M (n x p, 0/1)."""
        A = self.bt + M @ self.Ct
        B = self.bmu + M @ self.Cmu
        Q = self.bb + 2 * (M @ self.Cb) + np.einsum('ij,jk,ik->i', M, self.G, M)
        return A, B, np.maximum(Q, 0.0)

    def _n2(self, A, B, Q, n1=None):
        n1 = np.sqrt(Q) + EPS if n1 is None else n1
        v2 = Q / n1 ** 2 - 2 * B / n1 + self.mu2
        return np.sqrt(np.maximum(v2, 0.0)) + EPS

    def value_from(self, A, B, Q, frozen=False):
        if frozen:
            return (A / self.n1_full - self.mut) / self.n2_full
        n1 = np.sqrt(Q) + EPS
        return (A / n1 - self.mut) / self._n2(A, B, Q, n1)

    def f_mask(self, M, frozen=False):
        A, B, Q = self.scalars(np.atleast_2d(M).astype(float))
        return self.value_from(A, B, Q, frozen)

    def shapley_frozen(self):
        """Exact Shapley values of the additive (frozen) game."""
        return self.Ct / (self.n1_full * self.n2_full)

    def shapley_perm(self, n_perm, rng, batch=500):
        """Permutation-sampling Shapley values of the renormalising game, antithetic.
        Returns (mean, mean over first half, mean over second half)."""
        p = self.p
        half = n_perm // 2
        batch = max(1, min(batch, half // 2))      # at least two batches, one per half
        sums = [np.zeros(p), np.zeros(p)]
        counts = [0, 0]
        done = 0
        while done < half:
            nb = min(batch, half - done)
            perms = np.array([rng.permutation(p) for _ in range(nb)])
            perms = np.concatenate([perms, perms[:, ::-1]])           # antithetic
            nb2 = len(perms)
            A = np.full(nb2, self.bt); B = np.full(nb2, self.bmu); Q = np.full(nb2, self.bb)
            H = np.tile(self.Cb, (nb2, 1))        # H_j = b.C_j + sum_{a in S} G_{j a}
            prev = self.value_from(A, B, Q)
            contrib = np.zeros((nb2, p))
            rows = np.arange(nb2)
            for step in range(p):
                a = perms[:, step]
                Q = Q + 2 * H[rows, a] + self.G[a, a]
                A = A + self.Ct[a]; B = B + self.Cmu[a]
                H += self.G[a]
                cur = self.value_from(A, B, np.maximum(Q, 0.0))
                contrib[rows, a] = cur - prev
                prev = cur
            # pair i with its reverse i + nb: both go to the same half
            g = 0 if done < half / 2 else 1
            sums[g] += contrib.sum(0); counts[g] += nb2
            done += nb
        if counts[1] == 0:            # tiny budgets: split the single batch
            raise ValueError('n_perm too small for a split-half estimate')
        h1, h2 = sums[0] / counts[0], sums[1] / counts[1]
        return (sums[0] + sums[1]) / (counts[0] + counts[1]), h1, h2


# ── explainers, with the settings of the published run ───────────────────────
def run_explainers(f_mask, p, q, rng):
    import shap
    from lime.lime_base import LimeBase
    out = {}
    full = f_mask(np.ones(p))[0]
    out['occlusion'] = full - f_mask(np.ones((p, p)) - np.eye(p))
    ke = shap.KernelExplainer(f_mask, np.zeros((1, p)))
    # Two KernelSHAP configurations, set explicitly so the result does not depend
    # on the shap version. The published run used shap >= 0.47, whose default
    # l1_reg = "num_features(10)" keeps 10 nonzero values and zeroes the rest;
    # 'kernelshap' is the unregularised estimate (l1_reg=False).
    for name, l1 in (('kernelshap', False), ('kernelshap_top10', 'num_features(10)')):
        np.random.seed(q)                               # as run_xai_faithfulness (rep 0)
        out[name] = np.asarray(ke.shap_values(np.ones(p), nsamples=SHAP_NS, l1_reg=l1,
                                              silent=True)).ravel()
    Mk = np.ones((LIME_N, p))
    for i in range(1, LIME_N):
        k = rng.integers(1, p + 1)
        Mk[i, rng.choice(p, size=k, replace=False)] = 0
    y = f_mask(Mk)
    dist = 1.0 - Mk.sum(1) / p
    lb = LimeBase(kernel_fn=lambda d: np.sqrt(np.exp(-(d ** 2) / LIME_W ** 2)), random_state=0)
    _, expl, _, _ = lb.explain_instance_with_data(Mk, y[:, None], dist, 0, p, feature_selection='none')
    lw = np.zeros(p)
    for j, wt in expl:
        lw[j] = wt
    out['lime'] = lw
    return out


def compare(est, ref):
    from scipy.stats import spearmanr
    k = min(5, len(ref))
    return {'rho': float(spearmanr(est, ref).correlation),
            'top5': len(set(np.argsort(-est)[:k]) & set(np.argsort(-ref)[:k])) / k,
            'rel_l2': float(np.linalg.norm(est - ref) / (np.linalg.norm(ref) + 1e-300))}


def run_split(lang, seed, n_queries, n_perm):
    from anisomorphism.alignment import make_embeddings_train, split_indices
    from anisomorphism import explain as ex
    from run_xai_exact import load
    from run_ridge_xai import ridge_setting
    from run_xai_faithfulness import scorer
    src, en = load('flores', lang)
    tr, te = split_indices(len(src), seed)
    E = make_embeddings_train(src, en, lang, tr)
    W = ex.fit_procrustes(E['X'], E['Z'], tr)
    fits = {'cca10': ex.fit_cca_procrustes(E['X_raw'], E['Z_raw'], tr, n_comp=10)}
    setting, _ = ridge_setting(lang, seed)
    fits['ridge'] = ex.fit_ridge_cca_procrustes(E['X_raw'], E['Z_raw'], tr, *setting)
    rng_q = np.random.default_rng(50_000 + seed)
    queries = np.sort(rng_q.choice(te, size=min(n_queries, len(te)), replace=False))
    res = {'seed': seed, 'queries': queries.tolist(), 'models': {}}
    for model in METHODS:
        fit = fits.get(model)
        rows = []
        for q in queries:
            q = int(q)
            af = affine_form(model, E, W, fit, q)
            g = Game(af)
            p, pres = g.p, af['pres']
            # check the fast evaluator against the published pipeline on random coalitions
            f_pub, _, _ = scorer('procrustes' if model == 'procrustes' else 'cca', E, W, fit, q)
            rr = np.random.default_rng(q)
            M = (rr.random((64, p)) < rr.random((64, 1))).astype(float); M[0] = 1; M[1] = 0
            R = np.repeat(E['X_raw'][q][None], len(M), axis=0); R[:, pres] *= M
            err = float(np.abs(f_pub(R) - g.f_mask(M)).max())
            assert err < 1e-9, (lang, seed, model, q, err)
            # E1 on the present n-grams, as in the published comparison
            if model == 'procrustes':
                phi = ex.procrustes_attribution(E['X'][q], E['Z'][q], W)[0][pres]
            else:
                phi = ex.cca_attribution(fit, E['X_raw'][q], E['Z_raw'][q])['phi'][pres]
            t0 = time.time()
            ref_rem, h1, h2 = g.shapley_perm(n_perm, np.random.default_rng(10 ** 6 + q))
            t_ref = time.time() - t0
            ref_add = g.shapley_frozen()
            eff = abs(ref_rem.sum() - (g.f_mask(np.ones(p))[0] - g.f_mask(np.zeros(p))[0]))
            row = {'q': q, 'p': int(p), 'ref_eval_err': err, 'ref_seconds': t_ref,
                   'ref_rem_split_half_rho': compare(h1, h2)['rho'],
                   'ref_rem_efficiency_err': float(eff),
                   'e1_vs_ref_rem': compare(phi, ref_rem), 'e1_vs_ref_add': compare(phi, ref_add),
                   'ref_add_vs_ref_rem': compare(ref_add, ref_rem), 'games': {}}
            for game, frozen, ref in (('rem', False, ref_rem), ('add', True, ref_add)):
                ex_out = run_explainers(lambda Mk, fr=frozen: g.f_mask(Mk, fr), p, q,
                                        np.random.default_rng(7 * q + (1 if frozen else 0)))
                row['games'][game] = {m: {'vs_ref': compare(v, ref), 'vs_e1': compare(v, phi)}
                                      for m, v in ex_out.items()}
            rows.append(row)
        res['models'][model] = rows
    return res


def run_lang(args):
    lang, seeds, n_queries, n_perm = args
    t0 = time.time(); out = []
    for s in seeds:
        out.append(run_split(lang, s, n_queries, n_perm))
        print(f'  {lang} s{s} done ({time.time()-t0:.0f}s)', flush=True)
    return lang, out


def summarise(splits):
    out = {}
    for model in METHODS:
        rows = [r for s in splits for r in s['models'][model]]
        agg = {'n_queries': len(rows), 'mean_p': float(np.mean([r['p'] for r in rows])),
               'ref_rem_split_half_rho_median': float(np.median([r['ref_rem_split_half_rho'] for r in rows])),
               'ref_rem_split_half_rho_min': float(np.min([r['ref_rem_split_half_rho'] for r in rows])),
               'max_eval_err': float(max(r['ref_eval_err'] for r in rows)),
               'max_efficiency_err': float(max(r['ref_rem_efficiency_err'] for r in rows))}
        for key in ('e1_vs_ref_rem', 'e1_vs_ref_add', 'ref_add_vs_ref_rem'):
            agg[key] = {m: float(np.nanmean([r[key][m] for r in rows])) for m in ('rho', 'top5', 'rel_l2')}
        for game in ('rem', 'add'):
            for m in ('occlusion', 'kernelshap', 'kernelshap_top10', 'lime'):
                for vs in ('vs_ref', 'vs_e1'):
                    agg[f'{game}:{m}:{vs}'] = {k: float(np.nanmean([r['games'][game][m][vs][k] for r in rows]))
                                               for k in ('rho', 'top5', 'rel_l2')}
        out[model] = agg
    return out


if __name__ == '__main__':
    from anisomorphism import LANGS
    from anisomorphism.alignment import DIM
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--langs', nargs='*', default=LANGS)
    ap.add_argument('--seeds', nargs='*', type=int, default=[0, 1, 2])
    ap.add_argument('--n-queries', type=int, default=40)
    ap.add_argument('--n-perm', type=int, default=4000)
    ap.add_argument('-j', '--jobs', type=int, default=6)
    ap.add_argument('-o', '--out', required=True)
    a = ap.parse_args()
    t0 = time.time()
    jobs = [(l, a.seeds, a.n_queries, a.n_perm) for l in a.langs]
    if a.jobs > 1:
        from multiprocessing import get_context
        with get_context('spawn').Pool(a.jobs) as pool:
            res = dict(pool.map(run_lang, jobs))
    else:
        res = dict(run_lang(j) for j in jobs)
    out = {'d': DIM, 'seeds': a.seeds, 'n_queries_per_split': a.n_queries, 'n_perm': a.n_perm,
           'shap_nsamples': SHAP_NS, 'lime_width': LIME_W, 'lime_samples': LIME_N, 'langs': {}}
    for lang in a.langs:
        out['langs'][lang] = {'summary': summarise(res[lang]), 'per_split': res[lang]}
    out['seconds'] = time.time() - t0
    print(f'\n== d = {DIM}: Spearman with the matched reference (rem = renormalising removal game, '
          f'add = frozen additive game) and with E1')
    for lang in a.langs:
        for model in METHODS:
            s = out['langs'][lang]['summary'][model]
            line = (f"  {lang:<8} {model:<10} ref split-half {s['ref_rem_split_half_rho_median']:.3f} "
                    f"(min {s['ref_rem_split_half_rho_min']:.3f})  E1~rem {s['e1_vs_ref_rem']['rho']:.3f}")
            for game in ('rem', 'add'):
                line += f"  | {game}: " + ' '.join(
                    f"{m.replace('kernelshap', 'ks')[:7]} {s[f'{game}:{m}:vs_ref']['rho']:.3f}/{s[f'{game}:{m}:vs_e1']['rho']:.3f}"
                    for m in ('occlusion', 'kernelshap', 'kernelshap_top10', 'lime'))
            print(line, flush=True)
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    json.dump(out, open(a.out, 'w'), indent=1)
    print('wrote', a.out)
