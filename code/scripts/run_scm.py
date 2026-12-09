#!/usr/bin/env python3
"""Corrected Causal Anisomorphism SCM (paper Section VI-F).

Reproduces: the mediation decomposition is NOT estimable from six
language-level observations. Every structural coefficient's bootstrap interval
crosses zero and the proportion mediated changes sign under leave-one-out.

Writes to runs/ by default. results/ holds the reference values behind the
paper and is read-only; pass -o results/... deliberately to replace them.
"""
import argparse, json, os, sys, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import numpy as np
from anisomorphism import CausalAnisomorphismSCM

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('-i', '--results', default='results/results_split.json')
    ap.add_argument('--outcome', default='p1_cca_test',
                    choices=['p1_cca_test', 'p1_cca_insample'])
    ap.add_argument('-b', '--bootstrap', type=int, default=4000)
    ap.add_argument('-o', '--out', default='runs/scm_fixed.json')
    a = ap.parse_args()

    res = json.load(open(a.results))
    scm = CausalAnisomorphismSCM(res, outcome=a.outcome, exposure='ai_gap_eff')
    scm.summary()
    med = scm.causal_mediation_analysis(0.0)
    cf = scm.counterfactual_isometric()
    iv = scm.intervene_ai(0.0)
    print(f'\n  {"lang":<10}{"Obs":>8}{"do(A)":>9}{"ATE":>9}{"CF":>8}'
          f'{"NIE":>9}{"NDE":>9}{"% Med":>8}')
    for l in scm.langs:
        print(f'  {l:<10}{med[l]["obs_p1"]:>8.3f}{iv[l]["do_p1"]:>9.3f}'
              f'{iv[l]["ate"]:>+9.3f}{cf[l]["counterfactual_p1"]:>8.3f}'
              f'{med[l]["NIE"]:>+9.3f}{med[l]["NDE"]:>+9.3f}'
              f'{100*med[l]["proportion_mediated"]:>7.1f}%')
    bs = scm.bootstrap(B=a.bootstrap, a_star=0.0)
    lo, hi = bs['prop_med']
    print(f'\n  proportion mediated, bootstrap 95% CI: [{100*lo:.0f}%, {100*hi:.0f}%]')
    for k, name in [('g_iso', 'gamma_iso'), ('g_ai', 'gamma_A'), ('b_ai', 'beta_A')]:
        klo, khi = bs[k]
        print(f'  {name:<10} CI [{klo:+.3f}, {khi:+.3f}]  crosses zero: {klo < 0 < khi}')
    loo = [v for _, v in scm.leave_one_language_out(0.0)]
    print(f'  leave-one-language-out spans {100*min(loo):.0f}% to {100*max(loo):.0f}%')
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    json.dump({'beta': scm.beta.tolist(), 'gamma': scm.gamma.tolist(),
               'r2_iso': scm.r2_iso, 'r2_p1': scm.r2_p1, 'mediation': med,
               'counterfactual': cf, 'intervention': iv, 'bootstrap': bs},
              open(a.out, 'w'), indent=2)
    print(f'\nwrote {a.out}')
