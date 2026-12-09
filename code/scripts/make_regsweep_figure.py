#!/usr/bin/env python3
"""fig_xai_regsweep.pdf: attribution transfer against held-out P@1 across the
fixed ridge CCA settings of run_reg_sweep.py (runs/xai/regsweep/flores_<lang>.json).

Transfer is the excess loss of removing the top-50 n-grams by training attribution
over removing 50 random n-grams (points of held-out P@1; positive = the attributed
n-grams are needed on held-out pairs). One panel per language; the capacity ladder
(k = 2..200, lambda = 0.3) and the regularisation ladder (k = 200, lambda = 0.001..10)
are drawn as separate lines, Procrustes as a single point.

usage: make_regsweep_figure.py [-o figures]
"""
import argparse, json, os, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import use_body_font
use_body_font()                       # V2: body-text font in figures
from matplotlib.lines import Line2D
from make_xai_figures import ROOT, RUNS, DIM, LANGS, NAMES, COL, INK, MUTED, GRID, style

CAP = [f'k{k}_lam0.3_corr' for k in [2, 5, 10, 25, 50, 100, 200] + ([400, DIM] if DIM > 200 else [])]
REG = [f'k{DIM}_lam{l}_corr' for l in ('10', '3', '1', '0.3', '0.1', '0.01', '0.001')]


def fig_regsweep(out):
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6))
    for ax, lang in zip(axes.flat, LANGS):
        # V2: 50 random draws per split, corrected resampled t intervals (summarise_regsweep_r50.py)
        s = json.load(open(os.path.join(ROOT, RUNS, 'xai', 'regsweep_r50_summary.json')))[lang]['settings']
        xy = lambda lab: (100 * s[lab]['test'], 100 * s[lab]['excess50']['mean'])
        err = lambda lab: (100 * (s[lab]['excess50']['mean'] - s[lab]['excess50']['ci'][0]),
                           100 * (s[lab]['excess50']['ci'][1] - s[lab]['excess50']['mean']))
        for labs, col, mk in ((CAP, COL['tfidf'], 'o'), (REG, COL['labse'], 's')):
            x, y = zip(*[xy(l) for l in labs])
            lo, hi = zip(*[err(l) for l in labs])
            ax.errorbar(x, y, yerr=[lo, hi], fmt='none', ecolor=col, elinewidth=0.8, alpha=0.55, capsize=0)
            ax.plot(x, y, '-', color=col, lw=2, marker=mk, ms=4, mec='white', mew=0.6)
        for lab, txt in (('k2_lam0.3_corr', 'k=2'), (f'k{DIM}_lam0.001_corr', 'λ=0.001')):
            x, y = xy(lab)
            ax.annotate(txt, (x, y), xytext=(4, -9 if lab.startswith(f'k{DIM}_') else 4),
                        textcoords='offset points', fontsize=6.5, color=MUTED)
        x, y = xy('procrustes')
        lo, hi = err('procrustes')
        ax.errorbar([x], [y], yerr=[[lo], [hi]], fmt='none', ecolor=COL['afroxlmr'], elinewidth=0.8, alpha=0.55)
        ax.plot([x], [y], 'D', color=COL['afroxlmr'], ms=5, mec='white', mew=0.6)
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.set_title(NAMES[lang], color=INK, fontsize=9, loc='left')
        style(ax)
        ax.grid(axis='y', color=GRID, lw=0.6)
    for ax in axes[:, 0]:
        ax.set_ylabel('extra loss, top-50 (points)')
    for ax in axes[1]:
        ax.set_xlabel('held-out P@1 (%)')
    h = [Line2D([], [], color=COL['tfidf'], lw=2, marker='o', ms=4, label=f'ridge CCA, k = 2…{DIM} (λ = 0.3)'),
         Line2D([], [], color=COL['labse'], lw=2, marker='s', ms=4, label=f'ridge CCA, λ = 10…0.001 (k = {DIM})'),
         Line2D([], [], color=COL['afroxlmr'], lw=0, marker='D', ms=5, label='Procrustes')]
    fig.legend(handles=h, loc='lower center', ncol=3, frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('-o', '--out-dir', default=os.path.join(ROOT, 'figures'))
    a = ap.parse_args()
    fig_regsweep(os.path.join(a.out_dir, 'fig_xai_regsweep.pdf'))
    print('wrote fig_xai_regsweep.pdf')
