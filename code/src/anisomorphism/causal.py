"""Causal Anisomorphism SCM (notebook Section 7, Revision R4).

Three defects in the submitted implementation are repaired here; see the
project README and the paper's Section VI-F.
"""
import numpy as np


def _ols(A, y):
    """Least squares with R^2. Returns (coefficients, R^2)."""
    b, *_ = np.linalg.lstsq(A, y, rcond=None)
    ss_res = float(np.sum((y - A @ b) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return b, 1.0 - ss_res / (ss_tot + 1e-12)


class CausalAnisomorphismSCM:
    """
    SCM for cross-lingual alignment, fitted across language-level observations.

    Structural equations
    --------------------
      Δ_iso = β₀ + β_AI·AI_eff_gap + β_spec·δ_spec
      P@1   = γ₀ + γ_Δ·Δ_iso      + γ_AI·AI_eff_gap

    The second equation retains the exposure alongside the mediator. This is
    what makes NDE free rather than identically zero (defect D1) and what makes
    do(Δ_iso = 0) language-specific rather than constant (defect D2).

    Parameters
    ----------
    results  : dict lang → aggregated split result (SPLIT_RESULTS)
    outcome  : which P@1 to explain; default is the HELD-OUT CCA score
    exposure : 'ai_gap_eff' (rank-aware, default) or 'ai_gap' (legacy, ≡0)
    """

    def __init__(self, results, outcome='p1_cca_test', exposure='ai_gap_eff'):
        self.results = results
        self.langs = list(results.keys())
        self.outcome, self.exposure = outcome, exposure
        self.obs = {}
        for l in self.langs:
            a = results[l]['aniso']
            self.obs[l] = {'ai_gap_eff': a['ai_gap_eff'],
                           'ai_gap_legacy': a['ai_gap'],
                           'delta_iso': a['delta_iso'],
                           'delta_spec': a['delta_spec'],
                           'p1': results[l][outcome]}
        self._fit()

    def _fit(self):
        L = self.langs
        self.a = np.array([self.obs[l][self.exposure] for l in L])
        self.iso = np.array([self.obs[l]['delta_iso'] for l in L])
        self.dsp = np.array([self.obs[l]['delta_spec'] for l in L])
        self.y = np.array([self.obs[l]['p1'] for l in L])
        if np.ptp(self.a) < 1e-12:
            print(f'  WARNING: exposure "{self.exposure}" has zero variance across '
                  f'languages — no edge touching it is identifiable.')
        self.beta, self.r2_iso = _ols(
            np.column_stack([np.ones(len(L)), self.a, self.dsp]), self.iso)
        self.gamma, self.r2_p1 = _ols(
            np.column_stack([np.ones(len(L)), self.iso, self.a]), self.y)

    def observational_p1(self):
        return {l: self.obs[l]['p1'] for l in self.langs}

    def predict_p1(self, delta_iso, ai_gap):
        return float(np.clip(self.gamma[0] + self.gamma[1] * delta_iso
                             + self.gamma[2] * ai_gap, 0, 1))

    def intervene_ai(self, a_star=0.0):
        """
        do(AI_eff gap = a_star), propagated through Δ_iso to P@1.

        Renamed from intervene_feature_type(): this intervenes on the mediator
        AI, not on the feature extractor F. F is constant across the six
        observations, so do(F) is not identifiable here and the front-door
        formula of Section IV-F does not apply to this computation.
        a_star = 0 is an extrapolation beyond the observed support of AI_eff;
        pass a_star = self.a.min() for an interpolating alternative.
        """
        out = {}
        for i, l in enumerate(self.langs):
            new_iso = max(float(self.beta[0] + self.beta[1] * a_star
                                + self.beta[2] * self.dsp[i]), 0.0)
            new_p1 = self.predict_p1(new_iso, a_star)
            out[l] = {'obs_delta_iso': float(self.iso[i]), 'do_delta_iso': new_iso,
                      'obs_p1': float(self.y[i]), 'do_p1': new_p1,
                      'ate': new_p1 - float(self.y[i])}
        return out

    def intervene_whitening(self):
        """do(AI_eff gap = 0): whitening removes the directional-collapse term,
        leaving the residual driven by δ_spec."""
        return self.intervene_ai(a_star=0.0)

    def counterfactual_isometric(self):
        """
        do(Δ_iso = 0) — perfectly isometric spaces.

        D2 fix: the exposure term is retained, so the counterfactual is
        γ₀ + γ_AI·a_ℓ and differs across languages instead of collapsing to the
        single intercept γ₀.
        """
        out = {}
        for i, l in enumerate(self.langs):
            cf = float(np.clip(self.gamma[0] + self.gamma[2] * self.a[i], 0, 1))
            out[l] = {'obs_p1': float(self.y[i]), 'counterfactual_p1': cf,
                      'causal_effect_aniso': cf - float(self.y[i])}
        return out

    def causal_mediation_analysis(self, a_star=0.0):
        """
        Product-of-coefficients mediation (linear SEM; VanderWeele 2015) for a
        shift of the exposure from its observed value a_ℓ to a_star:

          NIE = γ_Δ · β_AI · (a* − a_ℓ)    through AI_eff → Δ_iso → P@1
          NDE = γ_AI ·        (a* − a_ℓ)    not through Δ_iso
          TE  = NIE + NDE

        D1 fix: NDE is no longer structurally zero, because γ_AI is estimated
        from the data rather than implied to be zero by identical expressions.
        """
        out = {}
        for i, l in enumerate(self.langs):
            shift = a_star - self.a[i]
            nie = float(self.gamma[1] * self.beta[1] * shift)
            nde = float(self.gamma[2] * shift)
            te = nie + nde
            out[l] = {'obs_p1': float(self.y[i]), 'TE': te, 'NIE': nie, 'NDE': nde,
                      'proportion_mediated': float(nie / te) if abs(te) > 1e-12
                                             else float('nan')}
        return out

    def bootstrap(self, B=4000, a_star=0.0, seed=0):
        """Percentile CIs by resampling the six languages with replacement.
        Crude at n=6, but it is the honest width to attach to these estimates."""
        rng = np.random.default_rng(seed)
        L = self.langs
        acc = {k: [] for k in ('prop_med', 'NIE', 'NDE', 'TE', 'cf_mean',
                               'ate_mean', 'g_iso', 'g_ai', 'b_ai')}
        for _ in range(B):
            pick = rng.choice(len(L), size=len(L), replace=True)
            sub = {f'{L[j]}#{t}': self.results[L[j]] for t, j in enumerate(pick)}
            try:
                m = CausalAnisomorphismSCM(sub, outcome=self.outcome,
                                           exposure=self.exposure)
                med = m.causal_mediation_analysis(a_star)
                pm = [v['proportion_mediated'] for v in med.values()
                      if np.isfinite(v['proportion_mediated'])]
                if not pm:
                    continue
                acc['prop_med'].append(np.mean(pm))
                acc['NIE'].append(np.mean([v['NIE'] for v in med.values()]))
                acc['NDE'].append(np.mean([v['NDE'] for v in med.values()]))
                acc['TE'].append(np.mean([v['TE'] for v in med.values()]))
                acc['cf_mean'].append(np.mean(
                    [v['counterfactual_p1'] for v in m.counterfactual_isometric().values()]))
                acc['ate_mean'].append(np.mean(
                    [v['ate'] for v in m.intervene_ai(a_star).values()]))
                acc['g_iso'].append(m.gamma[1]); acc['g_ai'].append(m.gamma[2])
                acc['b_ai'].append(m.beta[1])
            except Exception:
                continue
        return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
                for k, v in acc.items() if v}

    def leave_one_language_out(self, a_star=0.0):
        rows = []
        for held in self.langs:
            sub = {k: v for k, v in self.results.items() if k != held}
            m = CausalAnisomorphismSCM(sub, outcome=self.outcome, exposure=self.exposure)
            pm = [v['proportion_mediated']
                  for v in m.causal_mediation_analysis(a_star).values()
                  if np.isfinite(v['proportion_mediated'])]
            rows.append((held, float(np.mean(pm)) if pm else float('nan')))
        return rows

    def summary(self):
        print('\n' + '=' * 74)
        print('  CAUSAL ANISOMORPHISM SCM (REVISED) — FITTED PARAMETERS')
        print('=' * 74)
        print(f'  outcome  = {self.outcome}     exposure = {self.exposure}')
        print(f'  Δ_iso = {self.beta[0]:+.4f} {self.beta[1]:+.4f}·AI_eff_gap '
              f'{self.beta[2]:+.4f}·δ_spec        [R² = {self.r2_iso:.3f}]')
        print(f'  P@1   = {self.gamma[0]:+.4f} {self.gamma[1]:+.4f}·Δ_iso '
              f'{self.gamma[2]:+.4f}·AI_eff_gap   [R² = {self.r2_p1:.3f}]')
        print(f'  n = {len(self.langs)} language-level observations, 3 parameters '
              f'per stage → 3 residual df')
        print('  Identifiability: T and F are not variables in these data '
              '(F is constant),')
        print('  so only AI_eff → Δ_iso → P@1 is estimable; treat all quantities '
              'as exploratory.')
        print('=' * 74)
