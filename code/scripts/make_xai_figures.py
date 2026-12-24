#!/usr/bin/env python3
"""Figures for the XAI / encoder sections of the manuscript.

  fig_train_test_p1.pdf   train vs held-out P@1 per feature space and map
                          (runs/encoders/eval_flores_<lang>.json), one panel per language
  fig_xai_topk.pdf        held-out P@1 change when the top-k attributed n-grams
                          (ranked on training pairs) or k random n-grams are
                          removed (runs/xai/ablation/, runs/xai/ridge/flores_<lang>.json)
  fig_xai_categories.pdf  share of |phi| mass per n-gram category, present vs
                          absent, against the category's share of the features
                          (runs/xai/summary.json, runs/xai/e1/)
  fig_xai_deletion.pdf    mean drop in the gold cosine after deleting the top-m
                          n-grams of each explainer (runs/xai/e6e7/)
  fig_xai_example.pdf     exact attributions for two Yoruba held-out queries of
                          split 0 (recomputed from the data; Procrustes)

usage: make_xai_figures.py [-o figures]
"""
import argparse, glob, json, os, sys, unicodedata
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from anisomorphism.alignment import DIM

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..', '..')
RUNS = os.environ.get('RUNS', 'runs')   # results root; runs_d1000 for the d = 1000 rerun
# E6/E7 run folder for the deletion figure; e6e7_l1off = rerun with unregularised KernelSHAP
FAITH_SUB = os.environ.get('FAITH_SUB', 'e6e7_l1off')
LANGS = ['yoruba', 'isizulu', 'hausa', 'amharic', 'swahili', 'igbo']
NAMES = {'yoruba': 'Yorùbá', 'isizulu': 'isiZulu', 'hausa': 'Hausa',
         'amharic': 'Amharic', 'swahili': 'Swahili', 'igbo': 'Igbo'}
# categorical slots 1-3 of the reference palette, in fixed order
COL = {'tfidf': '#2a78d6', 'labse': '#eb6834', 'afroxlmr': '#1baf7a'}
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e4e3df'
TINT = {COL['tfidf']: '#cfe0f6', COL['labse']: '#fadbcc'}   # light fills for hatched (absent) bars
FEAT = {'tfidf': 'TF-IDF', 'labse': 'LaBSE', 'afroxlmr': 'AfroXLMR'}
MAPS = {'identity': 'no map', 'procrustes': 'Procrustes', 'cca': 'CCA-10 + Proc.', 'ridge': 'ridge CCA + Proc.'}
ROWS = [('tfidf', 'procrustes'), ('tfidf', 'cca'), ('tfidf', 'ridge'),
        ('labse', 'identity'), ('labse', 'procrustes'), ('labse', 'cca'), ('labse', 'ridge'),
        ('afroxlmr', 'identity'), ('afroxlmr', 'procrustes'), ('afroxlmr', 'cca'), ('afroxlmr', 'ridge')]

plt.rcParams.update({'font.size': 8, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.linewidth': 0.6})
from figstyle import use_body_font
use_body_font()                       # V2: figures in the body-text font (Palatino / TeX Gyre Pagella)


def style(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.grid(axis='x', color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def fig_train_test(out):
    d = {l: json.load(open(os.path.join(ROOT, RUNS, 'encoders', f'eval_flores_{l}.json')))['langs'][l]
         for l in LANGS}
    for l in LANGS:                     # ridge CCA: run_cca_diagnosis.py (TF-IDF), run_encoder_ridge.py (encoders)
        s = d[l]['summary']
        g = json.load(open(os.path.join(ROOT, RUNS, 'diagnosis', f'flores_{l}.json')))['langs'][l]['per_split']
        s['tfidf']['ridge'] = {'train': {'mean': np.mean([r['ridge']['train'] for r in g])},
                               'test': {'mean': np.mean([r['ridge']['test'] for r in g])}}
        e = json.load(open(os.path.join(ROOT, RUNS, 'encoders', f'ridge_flores_{l}.json')))['langs'][l]
        for f in ('labse', 'afroxlmr'):
            s[f]['ridge'] = {'train': {'mean': e[f]['summary']['train']}, 'test': e[f]['summary']['test']}
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.8), sharex=True, sharey=True)
    y = np.arange(len(ROWS))[::-1]
    for ax, lang in zip(axes.flat, LANGS):
        s = d[lang]['summary']
        for yi, (f, m) in zip(y, ROWS):
            tr, te = 100 * s[f][m]['train']['mean'], 100 * s[f][m]['test']['mean']
            ax.plot([te, tr], [yi, yi], color=COL[f], lw=1.2, alpha=0.5, solid_capstyle='round')
            ax.plot(tr, yi, 'o', ms=5, mfc='white', mec=COL[f], mew=1.4)
            ax.plot(te, yi, 'o', ms=5, mfc=COL[f], mec='white', mew=0.8)
        ax.set_title(NAMES[lang], color=INK, fontsize=9, loc='left')
        ax.set_xlim(-3, 103)
        style(ax)
    for ax in axes[:, 0]:
        ax.set_yticks(y)
        ax.set_yticklabels([f'{FEAT[f]}, {MAPS[m]}' for f, m in ROWS])
    for ax in axes[1]:
        ax.set_xlabel('P@1 (%), pool of 2009')
    h = [Line2D([], [], marker='o', ls='', mfc='white', mec=MUTED, mew=1.4, label='training pairs'),
         Line2D([], [], marker='o', ls='', mfc=MUTED, mec='white', label='held-out pairs')]
    h += [Line2D([], [], color=COL[f], lw=3, label=FEAT[f]) for f in COL]
    fig.legend(handles=h, loc='lower center', ncol=5, frameon=False, bbox_to_anchor=(0.55, -0.01))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)


def fig_topk(out):
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.4), sharex=True)
    mcol = {'procrustes': COL['tfidf'], 'cca': COL['labse'], 'ridge': COL['afroxlmr']}
    for ax, lang in zip(axes.flat, LANGS):
        d = json.load(open(os.path.join(ROOT, RUNS, 'xai', 'ablation', f'flores_{lang}.json')))
        s = d['langs'][lang]['summary']
        ks = d['topk']
        r = json.load(open(os.path.join(ROOT, RUNS, 'xai', 'ridge', f'flores_{lang}.json')))
        s['ridge'] = r['langs'][lang]['summary']['ablation']        # run_ridge_xai.py
        for m in ('procrustes', 'cca', 'ridge'):
            for pre, ls in (('top', '-'), ('randk', '--')):
                row = (lambda k: s['ridge'][f'{pre}{k}']) if m == 'ridge' else (lambda k: s[f'{pre}{k}'][m])
                v = [100 * row(k)['minus_baseline']['mean'] for k in ks]
                lo = [100 * row(k)['minus_baseline']['ci'][0] for k in ks]
                hi = [100 * row(k)['minus_baseline']['ci'][1] for k in ks]
                ax.plot(ks, v, ls, color=mcol[m], lw=2, marker='o' if pre == 'top' else None, ms=4)
                if pre == 'top':
                    ax.fill_between(ks, lo, hi, color=mcol[m], alpha=0.12, lw=0)
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.set_title(NAMES[lang], color=INK, fontsize=9, loc='left')
        ax.set_xticks(ks)
        style(ax)
        ax.grid(axis='y', color=GRID, lw=0.6)
    for ax in axes[:, 0]:
        ax.set_ylabel('Δ held-out P@1 (points)')
    for ax in axes[1]:
        ax.set_xlabel('source n-grams removed, k')
    h = [Line2D([], [], color=mcol['procrustes'], lw=2, label='Procrustes'),
         Line2D([], [], color=mcol['cca'], lw=2, label='CCA + Procrustes'),
         Line2D([], [], color=mcol['ridge'], lw=2, label='ridge CCA + Procrustes'),
         Line2D([], [], color=MUTED, lw=2, marker='o', ms=4, label='top-k by training attribution'),
         Line2D([], [], color=MUTED, lw=2, ls='--', label='k random')]
    fig.legend(handles=h, loc='lower center', ncol=5, frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)


def fig_topk_controls(out):
    """V2 Figure 4: held-out ablation with 100 random draws and matched controls
    (runs_d1000/xai/ablation_controls/, summary from summarise_ablation_controls.py)."""
    summ = json.load(open(os.path.join(ROOT, RUNS, 'xai', 'ablation_controls_summary.json')))
    fig, axes = plt.subplots(2, 6, figsize=(7.4, 3.6), sharex=True)
    mcol = {'procrustes': COL['tfidf'], 'ridge': COL['afroxlmr']}
    for j, lang in enumerate(LANGS):
        runs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(ROOT, RUNS, 'xai', 'ablation_controls', f'flores_{lang}_s*.json')))]
        ks = sorted(runs[0]['topk'], key=int)
        kx = [int(k) for k in ks]
        for i, m in enumerate(('procrustes', 'ridge')):
            ax = axes[i, j]
            def per_split(fn):
                return np.mean([[100 * (fn(r, k) - r['baseline'][m]) for k in ks] for r in runs], axis=0)
            top = per_split(lambda r, k: r['topk'][k]['top'][m])
            ci = np.array([summ[lang]['models'][m]['k'][k]['top_minus_baseline'][1] for k in ks]) * 100
            rmean = per_split(lambda r, k: np.mean([x[m] for x in r['topk'][k]['random']]))
            rlo = per_split(lambda r, k: np.quantile([x[m] for x in r['topk'][k]['random']], 0.025))
            rhi = per_split(lambda r, k: np.quantile([x[m] for x in r['topk'][k]['random']], 0.975))
            df_ = per_split(lambda r, k: np.mean(r['topk'][k]['match_df'][m]))
            fq = per_split(lambda r, k: r['topk'][k]['freq'][m])
            ax.fill_between(kx, rlo, rhi, color=MUTED, alpha=0.18, lw=0)
            ax.plot(kx, rmean, '--', color=MUTED, lw=1.3)
            ax.plot(kx, df_, ':', color=INK, lw=1.3)
            ax.plot(kx, fq, '-.', color=COL['labse'], lw=1.2)
            ax.fill_between(kx, ci[:, 0], ci[:, 1], color=mcol[m], alpha=0.15, lw=0)
            ax.plot(kx, top, '-', color=mcol[m], lw=1.8, marker='o', ms=3)
            ax.axhline(0, color=MUTED, lw=0.5)
            ax.set_xscale('log'); ax.set_xticks(kx); ax.set_xticklabels([str(k) for k in kx], fontsize=6.5)
            ax.minorticks_off()
            if i == 0:
                ax.set_title(NAMES[lang], color=INK, fontsize=8.5, loc='left')
            style(ax); ax.grid(axis='y', color=GRID, lw=0.6); ax.tick_params(labelsize=6.5)
    axes[0, 0].set_ylabel('Procrustes\nΔ held-out P@1')
    axes[1, 0].set_ylabel('ridge CCA\nΔ held-out P@1')
    fig.supxlabel('source n-grams removed, k', fontsize=8, color=INK, y=0.165)
    # every colour, line style and band in the panels has its own legend key:
    # line + band are drawn together (tuple handle) exactly as in the panels
    def band(c, a):
        return Patch(facecolor=c, alpha=a, lw=0)
    h = [(band(mcol['procrustes'], 0.15), Line2D([], [], color=mcol['procrustes'], lw=1.8, marker='o', ms=3)),
         (band(mcol['ridge'], 0.15), Line2D([], [], color=mcol['ridge'], lw=1.8, marker='o', ms=3)),
         (band(MUTED, 0.18), Line2D([], [], color=MUTED, lw=1.3, ls='--')),
         Line2D([], [], color=INK, lw=1.3, ls=':'),
         Line2D([], [], color=COL['labse'], lw=1.2, ls='-.')]
    labels = ['top-k by training attribution, Procrustes (band: 95% CI)',
              'top-k by training attribution, ridge CCA (band: 95% CI)',
              'k random: mean of 100 draws (band: 2.5\u201397.5% range)',
              'k matched in document frequency (mean of 20 sets)',
              'k most frequent']
    fig.legend(h, labels, loc='lower center', ncol=2, frameon=False, fontsize=6.5,
               handlelength=2.6, handleheight=1.3, columnspacing=2.5)
    fig.tight_layout(rect=(0, 0.19, 1, 1))
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)


CATS = ['word_boundary', 'word_internal', 'diacritic', 'ethiopic', 'punctuation']
CATCOL = dict(zip(CATS, ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4']))
CATNAME = {'word_boundary': 'word-boundary', 'word_internal': 'word-internal', 'diacritic': 'diacritic',
           'ethiopic': 'Ethiopic', 'punctuation': 'punctuation'}


def fig_categories(out):
    s = json.load(open(os.path.join(ROOT, RUNS, 'xai', 'summary.json')))['e1']
    rows = [('features', None, None), ('Procrustes, correct', 'procrustes', 'mass_correct'),
            ('Procrustes, failed', 'procrustes', 'mass_failed'), ('ridge CCA, correct', 'ridge', 'mass_correct'),
            ('ridge CCA, failed', 'ridge', 'mass_failed')]
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.2), sharex=True, sharey=True)
    y = np.arange(len(rows))[::-1]
    for ax, lang in zip(axes.flat, LANGS):
        files = sorted(glob.glob(os.path.join(ROOT, RUNS, 'xai', 'e1', f'flores_{lang}_s*.json')))
        nf = {}
        for f in files:
            for c, n in json.load(open(f))['xai']['procrustes']['n_features_by_category'].items():
                nf[c] = nf.get(c, 0) + n / (DIM * len(files))
        for yi, (lab, model, key) in zip(y, rows):
            left = 0.0
            for c in CATS:
                if model is None:
                    w = nf.get(c, 0.0)
                    if w:
                        ax.barh(yi, 100 * w, left=100 * left, color=CATCOL[c], height=0.7, edgecolor='white', lw=0.8)
                    left += w
                    continue
                if model == 'ridge':      # ridge CCA masses come from run_ridge_xai.py
                    r = json.load(open(os.path.join(ROOT, RUNS, 'xai', 'ridge', f'flores_{lang}.json')))
                    m = r['langs'][lang]['summary'][key].get(c)
                else:
                    m = s[lang][model]['mass'][key].get(c)
                if not m:
                    continue
                for part, alpha in (('present', 1.0), ('absent', 0.4)):
                    w = m[part]
                    ax.barh(yi, 100 * w, left=100 * left, color=CATCOL[c], alpha=alpha, height=0.7,
                            edgecolor='white', lw=0.8)
                    left += w
        ax.set_title(NAMES[lang], color=INK, fontsize=9, loc='left')
        ax.set_xlim(0, 100)
        style(ax)
    for ax in axes[:, 0]:
        ax.set_yticks(y)
        ax.set_yticklabels([r[0] for r in rows])
    for ax in axes[1]:
        ax.set_xlabel('share (%)')
    h = [Line2D([], [], color=CATCOL[c], lw=6, label=CATNAME[c]) for c in CATS]
    h += [Line2D([], [], color=MUTED, lw=6, label='present in sentence'),
          Line2D([], [], color=MUTED, alpha=0.4, lw=6, label='absent from sentence')]
    fig.legend(handles=h, loc='lower center', ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)


EXPL = [('exact', 'exact', INK, '-'), ('occlusion', 'occlusion', COL['tfidf'], '-'),
        ('lime_0.25', 'LIME', COL['labse'], '-'), ('kernelshap_20000', 'KernelSHAP', COL['afroxlmr'], '-'),
        ('random', 'random', MUTED, '--')]


def fig_deletion(out):
    fig, axes = plt.subplots(2, 6, figsize=(7.2, 3.3), sharex=True)
    m = np.arange(1, 11)
    for j, lang in enumerate(LANGS):
        files = sorted(glob.glob(os.path.join(ROOT, RUNS, 'xai', FAITH_SUB, f'flores_{lang}_s*.json')))
        runs = [json.load(open(f))['models'] for f in files]
        for i, model in enumerate(('procrustes', 'cca')):
            ax = axes[i, j]
            for key, lab, col, ls in EXPL:
                # a query with fewer than 10 present n-grams contributes to its first steps only
                d = [q['deletion'][key]['drops'] for r in runs for q in r[model]['per_query']]
                mean = [np.mean([x[k] for x in d if len(x) > k]) for k in range(len(m))]
                ax.plot(m, mean, ls, color=col, lw=1.2 if key == 'exact' else 1.8, zorder=3 if key == 'exact' else 2)
            if i == 0:
                ax.set_title(NAMES[lang], color=INK, fontsize=9, loc='left')
            ax.set_xticks([1, 5, 10])
            style(ax)
            ax.grid(axis='y', color=GRID, lw=0.6)
            ax.tick_params(labelsize=7)
    axes[0, 0].set_ylabel('Procrustes\ndrop in gold cosine')
    axes[1, 0].set_ylabel('CCA + Procrustes\ndrop in gold cosine')
    fig.supxlabel('n-grams deleted, m', fontsize=8, color=INK, y=0.07)
    h = [Line2D([], [], color=col, ls=ls, lw=1.5, label=lab) for _, lab, col, ls in EXPL]
    fig.legend(handles=h, loc='lower center', ncol=5, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)


def show(g):
    return unicodedata.normalize('NFC', g).replace(' ', '\u2423')


def fig_example(out, lang='yoruba', seed=0, top=10):
    """Exact Procrustes attributions on split `seed`: the shortest correctly retrieved
    held-out query (phi of the gold pair) and the shortest failed one (the lexical
    margin 2[cos(x,z') - cos(x,z)] split over n-grams)."""
    sys.path.insert(0, os.path.join(HERE, '..', 'src'))
    sys.path.insert(0, HERE)
    from anisomorphism.alignment import make_embeddings_train, split_indices
    from anisomorphism import explain as ex
    from run_xai_exact import load
    src, en = load('flores', lang)
    tr, te = split_indices(len(src), seed)
    E = make_embeddings_train(src, en, lang, tr)
    X, Z, Xr = E['X'], E['Z'], E['X_raw']
    names = np.array(E['vec_x'].get_feature_names_out())
    W = ex.fit_procrustes(X, Z, tr)
    S = (X @ W) @ Z.T
    rT, rS = ex.csls_terms(S)
    top1 = np.argmax(2 * S - rT[:, None] - rS[None, :], axis=1)
    ok = sorted([q for q in te if top1[q] == q], key=lambda q: len(src[q]))[0]
    bad = sorted([q for q in te if top1[q] != q], key=lambda q: len(src[q]))[0]
    phi_ok, _, _ = ex.procrustes_attribution(X[ok], Z[ok], W)
    phi_g, _, _ = ex.procrustes_attribution(X[bad], Z[bad], W)
    phi_d, _, _ = ex.procrustes_attribution(X[bad], Z[top1[bad]], W)
    mg = ex.csls_margin(S, bad, bad, int(top1[bad]), rS=rS)
    panels = [(phi_ok, ok, 'contribution to cos(gold)'),
              (2 * (phi_d - phi_g), bad, 'contribution to the lexical margin')]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1))
    info = {}
    any_absent = False
    for ax, (v, q, xl) in zip(axes, panels):
        idx = np.argsort(-np.abs(v))[:top][::-1]
        pres = ex.present_mask(Xr[q])[idx]
        col = np.where(v[idx] >= 0, COL['tfidf'], COL['labse'])
        ax.barh(np.arange(top), v[idx], color=col, height=0.7,
                alpha=1.0, edgecolor='white', lw=0.8)
        any_absent |= bool((~pres).any())
        for k in np.where(~pres)[0]:   # absent n-gram: light tint of its sign colour, hatched
            ax.barh(k, v[idx][k], color=TINT[col[k]], height=0.7, edgecolor=col[k], lw=1.0, hatch='////')
        ax.set_yticks(np.arange(top))
        ax.set_yticklabels([show(g) for g in names[idx]])
        ax.axvline(0, color=MUTED, lw=0.6)
        ax.set_xlabel(xl)
        style(ax)
        info[int(q)] = src[q]
    axes[0].set_title(f'correct query (gold ranked 1)', color=INK, fontsize=9, loc='left')
    axes[1].set_title(f'failed query (lexical {mg["lexical"]:+.3f}, hubness {mg["hubness"]:+.3f})',
                      color=INK, fontsize=9, loc='left')
    # legend keys drawn as bar-like boxes; the present/absent keys appear only when
    # a hatched (absent) bar is actually shown, so every key matches a bar
    h = [Patch(facecolor=COL['tfidf'], edgecolor=COL['tfidf'], label='positive'),
         Patch(facecolor=COL['labse'], edgecolor=COL['labse'], label='negative')]
    if any_absent:
        h = [Patch(facecolor=MUTED, edgecolor=MUTED, label='n-gram present (solid)'),
             Patch(facecolor='#d9d8d4', edgecolor=MUTED, hatch='////', label='n-gram absent (hatched)')] + h
    fig.legend(handles=h, loc='lower center', ncol=len(h), frameon=False, handlelength=2.2, handleheight=1.1)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)
    return {'correct': {'q': int(ok), 'src': src[ok], 'en': en[ok], 'sum_phi': float(phi_ok.sum())},
            'failed': {'q': int(bad), 'src': src[bad], 'en': en[bad], 'distractor_en': en[int(top1[bad])],
                       'margin': mg},
            'present_share_ok': float(np.abs(phi_ok[ex.present_mask(Xr[ok])]).sum() / np.abs(phi_ok).sum())}


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('-o', '--out-dir', default=os.path.join(ROOT, 'figures'))
    a = ap.parse_args()
    fig_topk_controls(os.path.join(a.out_dir, 'fig_xai_topk.pdf'))   # V2 (fig_topk: submitted version)
    print('wrote fig_xai_topk.pdf')
    fig_categories(os.path.join(a.out_dir, 'fig_xai_categories.pdf'))
    print('wrote fig_xai_categories.pdf')
    fig_deletion(os.path.join(a.out_dir, 'fig_xai_deletion.pdf'))
    print('wrote fig_xai_deletion.pdf')
    info = fig_example(os.path.join(a.out_dir, 'fig_xai_example.pdf'))
    json.dump(info, open(os.path.join(ROOT, RUNS, 'xai', 'example_yoruba_s0.json'), 'w'), indent=1, ensure_ascii=False)
    print('wrote fig_xai_example.pdf', json.dumps(info, ensure_ascii=False))
    if all(os.path.exists(os.path.join(ROOT, RUNS, 'encoders', f'eval_flores_{l}.json')) for l in LANGS):
        fig_train_test(os.path.join(a.out_dir, 'fig_train_test_p1.pdf'))
        print('wrote fig_train_test_p1.pdf')
