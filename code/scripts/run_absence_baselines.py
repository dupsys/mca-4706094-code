#!/usr/bin/env python3
"""Absence mass under alternative baselines and centring (Revision V2; reviewers 1, 2 #2).

The exact attribution E1 (paper Section 3.5) is the Shapley value of a linear game
whose baseline sets every feature to its training mean. An absent n-gram then has
phi_a = -xbar_a t_a / c != 0, which is where the 30--51% "absence mass" comes from.
That share is a property of the baseline. Here it is recomputed, for the same fitted
models and the same held-out gold pairs, under:

  mean      training-mean baseline (the paper)
  zero      empty-sentence baseline in the l2-normalised space, normalisers frozen:
            phi_a = u_a t_a / c, zero for every absent n-gram; the remainder of the
            score, -xbar.t / c, is a constant that belongs to no n-gram
  median    per-feature training-median baseline: phi_a = (u_a - med_a) t_a / c
            (+ constant); most n-grams have median 0, so absence mass is small
For CCA the same three, with the CCA standardisation mean m replaced by 0 or the
median. Also, as an alternative centring of the MODEL rather than of the explanation:
  nocentre  Procrustes fitted on l2-normalised rows without centring; held-out P@1 and
            absence mass (zero by construction).

Shares are of sum_a |phi_a| (plus |constant| where there is one), averaged over the
held-out queries; correct and failed queries are reported separately.

usage: TFIDF_DIM=1000 RUNS=runs_d1000 run_absence_baselines.py [--langs ...] [-k 15] -o out.json
"""
import argparse, json, os, sys, time, warnings
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
sys.path.insert(0, HERE)
import numpy as np


def shares(phi, const, present):
    tot = np.abs(phi).sum() + abs(const)
    return {'absent': float(np.abs(phi[~present]).sum() / tot),
            'present': float(np.abs(phi[present]).sum() / tot),
            'constant': float(abs(const) / tot)}


def procrustes_terms(u, xbar, t, c, base):
    """phi and constant of the linear game with baseline `base` (normalisers frozen)."""
    phi = (u - base) * t / c
    const = float((base - xbar) @ t / c)          # v(empty) = score - sum(phi)
    return phi, const


def run_split(lang, seed):
    from anisomorphism.alignment import make_embeddings_train, split_indices, _row_unit
    from anisomorphism.utils import normalise_ref, csls
    from anisomorphism import explain as ex
    from run_xai_exact import load
    from run_ridge_xai import ridge_setting
    src, en = load('flores', lang)
    tr, te = split_indices(len(src), seed)
    E = make_embeddings_train(src, en, lang, tr)
    X, Z, Xr, Zr = E['X'], E['Z'], E['X_raw'], E['Z_raw']
    xbar = E['mu_x']
    U = _row_unit(Xr)
    med = np.median(U[tr], axis=0)
    W = ex.fit_procrustes(X, Z, tr)
    S = csls(X @ W, Z)
    ok = S[te].argmax(1) == te
    out = {'seed': seed, 'n_test': int(len(te)), 'median_nonzero_features': int((med > 0).sum()), 'models': {}}
    rows = {b: [] for b in ('mean', 'zero', 'median')}
    for q in te:
        u = U[q]; c = np.linalg.norm(u - xbar) + 1e-10; t = W @ Z[q]
        pres = Xr[q] > 0
        phi_mean = ex.procrustes_attribution(X[q], Z[q], W)[0]
        for b, base in (('mean', xbar), ('zero', np.zeros_like(xbar)), ('median', med)):
            phi, const = procrustes_terms(u, xbar, t, c, base)
            if b == 'mean':
                assert np.allclose(phi, phi_mean, atol=1e-12) and abs(const) < 1e-12
            rows[b].append(shares(phi, const, pres))
    out['models']['procrustes'] = {b: summarise(v, ok) for b, v in rows.items()}
    # model without centring: l2-normalised rows only
    X0, Z0 = U, _row_unit(Zr)
    W0 = ex.fit_procrustes(X0, Z0, tr)
    S0 = csls(X0 @ W0, Z0)
    out['models']['procrustes']['nocentre'] = {
        'p1': float(np.mean(S0[te].argmax(1) == te)), 'p1_centred': float(ok.mean()), 'absent_share': 0.0}

    # ridge CCA: baseline on the raw (standardised) input of the CCA projection
    setting, _ = ridge_setting(lang, seed)
    fit = ex.fit_ridge_cca_procrustes(Xr, Zr, tr, *setting)
    Sr = csls(fit['P'] @ fit['W'], fit['Q'])
    okr = Sr[te].argmax(1) == te
    cca = fit['cca']; m, sd, R = cca._x_mean, cca._x_std, cca.x_rotations_
    medr = np.median(Xr[tr], axis=0)
    rr = {b: [] for b in ('mean', 'zero', 'median')}
    for q in te:
        a = ex.cca_attribution(fit, Xr[q], Zr[q])
        # phi_a = (r_a - m_a)/sd_a * (R_a . t) / (a1 a2): linear in (r_a - baseline_a)
        p_ = ((Xr[q] - m) / sd) @ R
        a1 = np.linalg.norm(p_) + 1e-10
        a2 = np.linalg.norm(p_ / a1 - fit['mu_p']) + 1e-10
        Cz, bz = ex._side_contributions(Zr[q], cca._y_mean, cca._y_std, cca.y_rotations_, fit['mu_q'])
        t = fit['W'] @ (Cz.sum(0) + bz)
        g = (R @ t) / (sd * a1 * a2)
        phi_mean = a['phi']
        pres = Xr[q] > 0
        for b, base in (('mean', m), ('zero', np.zeros_like(m)), ('median', medr)):
            phi = g * (Xr[q] - base)
            const = a['score'] - phi.sum()
            if b == 'mean':
                assert np.allclose(phi, phi_mean, atol=1e-10)
            rr[b].append(shares(phi, const, pres))
    out['models']['ridge'] = {b: summarise(v, okr) for b, v in rr.items()}
    return out


def summarise(rows, ok):
    ok = np.asarray(ok)
    f = lambda sel, key: float(np.mean([r[key] for r, s in zip(rows, sel) if s])) if sel.any() else None
    return {part: {'all': f(np.ones_like(ok), part), 'correct': f(ok, part), 'failed': f(~ok, part)}
            for part in ('absent', 'present', 'constant')}


if __name__ == '__main__':
    from anisomorphism import LANGS
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--langs', nargs='*', default=LANGS)
    ap.add_argument('-k', '--splits', type=int, default=15)
    ap.add_argument('-o', '--out', required=True)
    a = ap.parse_args()
    out = {'langs': {}}
    for lang in a.langs:
        t0 = time.time()
        runs = [run_split(lang, s) for s in range(a.splits)]
        agg = {}
        for model in ('procrustes', 'ridge'):
            agg[model] = {}
            for b in ('mean', 'zero', 'median'):
                agg[model][b] = {part: {grp: float(np.mean([r['models'][model][b][part][grp] for r in runs
                                                            if r['models'][model][b][part][grp] is not None]))
                                        for grp in ('all', 'correct', 'failed')}
                                 for part in ('absent', 'present', 'constant')}
        nc = [r['models']['procrustes']['nocentre'] for r in runs]
        agg['procrustes']['nocentre'] = {'p1': float(np.mean([x['p1'] for x in nc])),
                                         'p1_centred': float(np.mean([x['p1_centred'] for x in nc])),
                                         'p1_diff': [float(x['p1'] - x['p1_centred']) for x in nc]}
        out['langs'][lang] = {'summary': agg, 'per_split': runs}
        p = agg['procrustes']; r = agg['ridge']
        print(f"{lang:<8} absent share (correct/failed)  Procrustes mean {p['mean']['absent']['correct']:.2f}/{p['mean']['absent']['failed']:.2f}"
              f"  zero {p['zero']['absent']['all']:.2f} (const {p['zero']['constant']['all']:.2f})"
              f"  median {p['median']['absent']['correct']:.2f}/{p['median']['absent']['failed']:.2f}"
              f" | ridge mean {r['mean']['absent']['correct']:.2f}/{r['mean']['absent']['failed']:.2f}"
              f"  median {r['median']['absent']['correct']:.2f}/{r['median']['absent']['failed']:.2f}"
              f" | P@1 no-centre {100*p['nocentre']['p1']:.1f} vs {100*p['nocentre']['p1_centred']:.1f}"
              f"  ({time.time()-t0:.0f}s)", flush=True)
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    json.dump(out, open(a.out, 'w'), indent=1)
    print('wrote', a.out)
