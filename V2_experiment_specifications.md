# Revision V2 — specifications of the new analyses

Every analysis below is implemented and runs in the pinned environment of
`code/requirements-lock.txt` (numpy 1.24.4, scipy 1.11.4, scikit-learn 1.2.1,
shap 0.44.1, lime 0.2.0.1; CPU). All of them use the leakage-free protocol of the
paper: vocabulary, IDF, centring means, CCA / ridge CCA projections, rotations and the
ridge setting are fitted on the training rows of a split only; held-out rows are used
only to score retrieval over the full pool of N targets (CSLS, k = 5), unless a test is
about that pool itself (A4). Splits are `split_indices(N, seed)`, seeds 0–14 for
FLORES-200 (1607 / 402), stored in `data/splits/`.

Environment variables: `TFIDF_DIM` (200 or 1000) and `RUNS` (`runs` or `runs_d1000`).
Statistics: per-split differences summarised with the corrected resampled t test of
Nadeau and Bengio (`run_xai_ablation.corrected_t`; variance factor 1/K + n_test/n_train,
K − 1 degrees of freedom); Holm correction over the family stated for each analysis.

| ID | Reviewer theme | Script | Output | Paper |
|---|---|---|---|---|
| A1 | J (bound) | `run_spectral_bound.py`, `tests/test_spectral_bound.py` | `runs*/spectral_bound.json` | App. A, §5.5 |
| A2 | G (CSLS outcomes) | `run_csls_flips.py` | `runs*/csls_flips/flips.json` | §4.2, §4.6, Table A2 |
| A3 | G (inductive CSLS) | `run_csls_inductive.py` | `runs*/csls_inductive/inductive.json` | §3.7, §4.2, Table A3 |
| A4 | B (matched games) | `run_matched_game.py` | `runs*/matched_game/matched.json` | §4.3, Table 6 |
| A5 | B (full faithfulness rerun) | `run_xai_faithfulness.py --shap-l1-reg false`, `make_faith_table.py` | `runs*/xai/e6e7_l1off`, `e6e7_ridge_l1off` | Table 5, Figure 3, §4.3, §4.6 |
| A6 | C (ablation controls) | `run_ablation_controls.py`, `run_ablation_controls_xl.py` | `runs_d1000/xai/ablation_controls*/` | §4.4, Figure 4 |
| A7 | C (sweep) | `run_reg_sweep.py --topk 50 --repeats 50` | `runs_d1000/xai/regsweep_r50/` | §4.5, Figure 5 |
| A8 | D (absence) | `run_absence_baselines.py` | `runs_d1000/absence/absence_baselines.json` | §4.2, Table A6 |
| A9 | E (diacritics) | `run_diacritic_audit.py`, `run_strip_by_marking.py` | `runs/diacritic_audit/`, `runs_d1000/diacritic/` | §4.4, §5.1, Tables A4–A5 |
| A10 | F (domain shift) | `run_domain_shift.py` | `runs_d1000/domain_shift/` | §4.6 (new) |
| A11 | H (selection stability) | `run_ridge_selection_stability.py` | `runs_d1000/diagnosis_stability/` | §4.1 |
| A12 | I (encoder probe) | `run_encoder_probe.py`, `encoders_local.py` | `runs_d1000/encoder_probe/labse_probe.json` | §4.8 |
| A13 | K (reproducibility) | `export_splits.py`, `.github/workflows/ci.yml` | `data/splits/` | Data availability |

## A1 Spectral bound (Appendix A)
- Inputs: the normalised FLORES-200 spaces (all N = 2009 rows, descriptive), the proverb corpus.
- Procedure: Δ_iso = ‖XXᵀ − ZZᵀ‖²_F / n²; δ²_spec over sorted, zero-padded eigenvalues of XᵀX/n and ZᵀZ/n; remainder R = 2(Σ λ_i μ_i − ‖XᵀZ‖²_F / n²); Corollary A1 (λ_min form). Checks: Reviewer 3's Hadamard counterexample (Δ_iso = 1/48 < 1/32 = submitted bound; Prop. A1 tight); 2000 random pairs including n < d.
- Output: Δ_iso, δ²_spec, R, Corollary value per language and d.

## A2 Cosine vs CSLS top-1
- Procedure: for each held-out query, top-1 target under cosine and under CSLS over the same pool and fitted map. Counts of changed top-1, cosine-wrong→CSLS-right (fixes), the reverse (breaks), both wrong but different.
- Statistics: per-split P@1(CSLS) − P@1(cosine), corrected resampled t; Holm over 18 tests (6 languages × 3 models).
- Check: CSLS outcomes reproduce the published per-query outcomes of `run_cca_diagnosis.py` (exact for ridge CCA; ≤ 2 queries per split for Procrustes at d = 1000, rank-deficient cross-covariance; recorded for CCA-10).

## A3 Strictly inductive CSLS
- Standard: r_S(z_j) over all N mapped source rows (uses unlabelled held-out sources). Inductive: r_S over the training source rows only; r_T over the candidate pool (constant per query). Pool unchanged.
- Statistics: inductive − standard P@1, inductive − cosine P@1, corrected resampled t, Holm over 18; hubness-dominant share of failures under each.

## A4 Matched-game explainer comparison
- Sample: 40 held-out queries from each of splits 0–2 in each language (720 per model and d), Procrustes, CCA-10, ridge CCA, d = 1000 and 200.
- Games on the gold-pair cosine: G_rem (removal of present n-grams with every normalisation recomputed; = E2) and G_add (same with the normalisers frozen; additive, Shapley values exact = u_a t_a / c).
- Reference for G_rem: permutation-sampling Shapley values, 4000 antithetic permutations, computed by accumulating q·t, q·μ and ‖q‖² along each permutation; split-half reliability; efficiency check. Fast evaluator checked against `run_xai_faithfulness.scorer` on 64 random coalitions per query (≤ 1e-9).
- Explainers: occlusion; KernelSHAP 20,000 coalitions, all-removed background, `l1_reg=False` and `l1_reg='num_features(10)'` (default of shap ≥ 0.47, used in the submitted version); LIME text-style, 1000 masks, width 0.25.
- Metrics: Spearman ρ, top-5 overlap and relative L2 error against the matched reference and against E1.

## A5 Full faithfulness rerun (Table 5)
- Same flags as the published run (all 402 queries per split, 15 splits, 20,000 coalitions, width 0.25) with KernelSHAP unregularised. Reproduction check: exact, occlusion, LIME and random agree with the published per-query deletion curves to ≤ 3e-14 (ridge CCA, Procrustes up to 2e-4 per split; CCA-10 varies with BLAS threads, up to 0.07 per-split AOPC).
- Statistics: AOPC(explainer) − AOPC(exact) per split, corrected resampled t.

## A6 Ablation with matched controls
- Per split and model (Procrustes; ridge CCA at the split's validation-selected setting, held fixed), held-out P@1 after removing a set A of source columns (zero, re-normalise rows, refit on training rows):
  - top: k ∈ {10, 20, 50, 100} n-grams with the largest mean |φ_a| over the training pairs (own model);
  - random: 100 uniformly random k-sets (shared by the two models) — full null distribution per split;
  - matched (20 sets each, decile-matched to `top`, without replacement; exact match for length): document frequency in the training rows (= IDF match, since sklearn's smoothed IDF is a strictly decreasing function of DF), mean raw TF-IDF value, n-gram length, cross-lingual correlation (max |Pearson| with any English feature), mutual information (max binary MI with any English feature);
  - freq: the k n-grams with the highest training document frequency;
  - categories: every n-gram of a category against 30 random sets of the same size.
- Statistics: per split, top − mean(control); corrected resampled t over 15 splits (95% CI, two-sided p); Holm over all language × model × k tests of one control family; empirical percentile of `top` within the 100 random draws per split.

## A7 Ridge sweep with 50 random draws
- The 15 fixed ridge settings (capacity ladder k ∈ {2, …, 1000} at λ = 0.3; λ ladder at k = 1000) plus Procrustes; removal size 50; 50 random sets per split drawn once and shared by all settings (paired across settings).
- Statistics: excess loss = P@1(random) − P@1(top) per split; corrected resampled t CI per setting and language; Holm over settings × languages; null-transfer statements only where the CI excludes effects larger than 1 point.

## A8 Absence mass under alternative baselines
- Same fitted models and held-out gold pairs; φ_a = (u_a − b_a) t_a / c with normalisers frozen for b = training mean (paper), per-feature training median, and zero (empty sentence; the remainder is a constant); ridge CCA on the standardised input of the projection. Also Procrustes fitted without centring (held-out P@1, corrected resampled t).

## A9 Diacritics
- Audit (`run_diacritic_audit.py`): word types grouped by stripped form; coverage of merged types, tokens, sentences; variant pairs classified by tone marks / dots below / both / marked vs fully unmarked; sentence-level tone-mark density; review sheet of the 150 most frequent variant pairs per language for native-speaker judgement (`runs/diacritic_audit/*_review_sheet.tsv`, column `native_speaker_judgement` empty).
- Tests (`run_strip_by_marking.py`): (1) concentration of unmarked forms of usually marked words in sentences without tone marks; (2) per-query held-out correctness with and without stripping, grouped by the tone marking of the query, 15 splits, Procrustes and ridge CCA.

## A10 Domain shift (FLORES-200 → NTREX-128)
- NTREX-128 newstest2019 references for the six languages (1997 pairs, CC BY-SA 4.0, `data/ntrex128/`), never used for fitting. Per FLORES split: models fitted on FLORES training rows; NTREX vectorised with the FLORES vocabulary and mapped; retrieval within NTREX (N = 1997).
- Ablation: top-k (k ∈ {50, 100}) by FLORES training attributions vs 30 random k-sets, refitted on FLORES; P@1 on FLORES held-out and on NTREX.
- Uncertainty: split-to-split (variation over the 15 training subsets, NTREX fixed) and corpus (bootstrap over NTREX query sentences of the split-averaged per-query difference, B = 2000).

## A11 Ridge selection stability
- Repeated inner validation: 5 inner 80/20 splits of the training rows (seeds seed + 1000 + r; r = 0 is the published one), grid of 112 settings; choice by mean validation P@1. Reports the single-split choices, the repeated choice, their held-out P@1 (from the published grid of held-out values) and the held-out range of the five best settings.

## A12 Encoder probe (approximate)
- LaBSE as released (CLS → Dense → normalise; reproduces the cached embeddings to 3e-7); split 0, 50 held-out queries per language.
- Word-level TF-IDF attribution = exact Procrustes φ over present n-grams assigned to the words that contain them; LaBSE word occlusion = drop in gold cosine when the word is deleted. Spearman per query; deletion of the top-3 TF-IDF words vs 3 random words (20 draws) vs LaBSE's own top-3 (upper reference); Wilcoxon signed-rank test; gold rank under CSLS over the 2009 cached targets.

## A13 Reproducibility
- `data/splits/flores200_K15.json`, `proverbs_K30.json` (checked against `split_indices` in CI); `.github/workflows/ci.yml` (Python 3.11, `requirements-lock.txt`, pytest); `code/requirements.txt` pins numpy < 1.25 (later releases break ties differently in `TfidfVectorizer(max_features)` and change the vocabulary).
