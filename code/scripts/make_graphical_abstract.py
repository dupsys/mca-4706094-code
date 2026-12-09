#!/usr/bin/env python3
"""Graphical abstract of the revised manuscript (mca-4706094), in the layout of the
original one (18 x 11.6 in; PNG at 200 dpi = 3600 x 2320 px, and PDF).

Every statement follows the revised manuscript: exactness of the pairwise cosine, the
CSLS gain, absence relative to the training-mean baseline, the explainer comparison
with KernelSHAP unregularised, and transfer against matched controls and on NTREX-128.

usage: make_graphical_abstract.py -o MCA_Graphical_Abstract_Revised   (writes .png and .pdf)
"""
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle

W, H = 2390, 1540                       # layout units (px of the original at 1x)
NAVY, TEAL, PURPLE, ORANGE, GREY = '#1B2A47', '#0E7C7B', '#6A55A0', '#C0621A', '#5B6475'
BG, CARD, EDGE = '#F5F6FA', '#FFFFFF', '#DADDE6'
TEAL_L, PURPLE_L, ORANGE_L, BLUE_L = '#E8F4F3', '#EFEBF7', '#FDF1E4', '#EEF1F8'

plt.rcParams.update({'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans'})
fig = plt.figure(figsize=(18, 11.6), dpi=200)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis('off')
fig.patch.set_facecolor(BG)
FS = 11.6 / 1540 * 72        # points per layout unit (height-based)


def box(x, y, w, h, fc=CARD, ec=EDGE, r=14, lw=1.4):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}',
                                fc=fc, ec=ec, lw=lw, zorder=1))


def txt(x, y, s, size, color=NAVY, weight='normal', ha='left', va='center', style='normal'):
    if weight in ('left', 'center', 'right'):      # alignment passed positionally
        weight, ha = 'normal', weight
    ax.text(x, y, s, fontsize=size * FS, color=color, fontweight=weight, ha=ha, va=va, fontstyle=style, zorder=3)


def chip(x, y, w, h, s, fc, ec, color, size=22):
    box(x, y, w, h, fc=fc, ec=ec, r=10, lw=1.2)
    txt(x + w / 2, y + h / 2, s, size, color, 'bold', 'center')


def badge(x, y, n, color):
    ax.add_patch(Circle((x, y), 30, fc=color, ec='none', zorder=2))
    txt(x, y + 1, str(n), 28, 'white', 'bold', 'center')


def arrow(x0, y0, x1, y1, color='#8A93A6'):
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='-|>', color=color, lw=2.2,
                                                                  mutation_scale=16), zorder=2)


def mark(x, y, ok=True):
    c = TEAL if ok else ORANGE
    ax.add_patch(Circle((x, y), 17, fc=c if ok else 'white', ec=c, lw=2, zorder=2))
    txt(x, y + 1, '✓' if ok else '!', 22 if ok else 20, 'white' if ok else c, 'bold', 'center')


# ── header ──
txt(93, 75, 'GRAPHICAL ABSTRACT', 17, TEAL, 'bold')
txt(93, 140, 'Exact but not always transferable', 46, NAVY, 'bold')
txt(93, 207, 'Explaining linear cross-lingual sentence retrieval for six African languages', 27, GREY)
box(1762, 190, 535, 55, fc='#E3F0EF', ec='#E3F0EF', r=27)
txt(2029, 217, 'Train-only fitting and tuning', 21, TEAL, 'bold', 'center')

# ── panel 1: data ──
box(93, 286, 624, 590)
badge(155, 340, 1, TEAL); txt(207, 340, 'Paired sentences', 30, NAVY, 'bold')
for i, lang in enumerate(['Yorùbá', 'isiZulu', 'Hausa', 'Amharic', 'Swahili', 'Igbo']):
    chip(125 + (i % 2) * 293, 389 + (i // 2) * 77, 267, 60, lang, TEAL_L, '#CFE6E3', TEAL, 22)
arrow(405, 613, 405, 636, TEAL)
chip(239, 644, 332, 60, 'English', BLUE_L, '#D9DFEC', NAVY, 24)
txt(125, 744, 'FLORES-200', 26, NAVY, 'bold')
txt(125, 785, '2,009 pairs per language, 15 held-out splits', 18.5, GREY)
txt(125, 830, 'NTREX-128 news: out-of-domain test', 18.5, PURPLE, 'bold')

# ── panel 2: model and exact decomposition ──
box(777, 286, 763, 590)
badge(839, 340, 2, PURPLE); txt(891, 340, 'Linear alignment', 30, NAVY, 'bold')
txt(1158, 405, 'TF-IDF n-grams', 27, NAVY, 'bold', 'center')
txt(1158, 448, 'Source: characters  •  English: words', 19, GREY, 'center')
for x, w, s in ((811, 222, 'Procrustes'), (1046, 198, 'CCA-10'), (1257, 249, 'Ridge CCA')):
    chip(x, 491, w, 64, s, PURPLE_L, '#DCD3EC', PURPLE, 21)
arrow(1158, 566, 1158, 593, PURPLE)
box(811, 605, 695, 152, fc='#F6F4FA', ec='#DCD3EC', r=12)
txt(1158, 637, 'Exact decomposition of the pairwise cosine', 20.5, PURPLE, 'bold', 'center')
txt(1158, 690, r'$\cos(x,z) = \phi_1 + \cdots + \phi_d + \phi_0$', 30, NAVY, ha='center')
txt(1158, 734, r'$\phi_0 = 0$ for Procrustes', 15, GREY, ha='center')
txt(1158, 795, 'CSLS retrieval', 26, NAVY, 'bold', 'center')
txt(1158, 836, 'adds 11–25 points over cosine; not decomposed', 18.5, GREY, ha='center')

# ── panel 3: what the attributions show ──
box(1600, 286, 697, 590)
badge(1662, 340, 3, TEAL); txt(1714, 340, 'Exact reference', 30, NAVY, 'bold')
chip(1634, 398, 294, 65, 'Present n-grams', TEAL_L, '#CFE6E3', TEAL, 20)
chip(1945, 398, 318, 65, 'Absent n-grams', ORANGE_L, '#F1D8BC', ORANGE, 20)
txt(1948, 508, 'Relative to the training mean,', 19.5, GREY, ha='center')
txt(1948, 583, '30–51%', 60, TEAL, 'bold', 'center')
txt(1948, 648, 'of attribution falls on', 20, NAVY, ha='center')
txt(1948, 685, 'absent n-grams (1–7% under a median baseline)', 18, NAVY, 'bold', 'center')
ax.plot([1638, 2259], [730, 730], color=EDGE, lw=1.4, zorder=2)
txt(1948, 775, 'Errors left after CSLS are lexical', 23, NAVY, 'bold', 'center')
txt(1948, 822, 'Hubness dominates ≤ 10.9% of the remaining failures', 17.5, GREY, ha='center')

# connectors
ax.plot([617, 1948], [910, 910], color='#A8B0C0', lw=1.6, zorder=0)
for x in (617, 1745):
    arrow(x, 910, x, 944, TEAL)
arrow(1948, 880, 1948, 905, TEAL)

# ── test 1: faithfulness ──
box(93, 956, 1048, 372)
txt(126, 1008, 'TEST 1', 17, TEAL, 'bold'); txt(245, 1008, 'Faithfulness', 31, NAVY, 'bold')
txt(126, 1060, 'Agreement with the exact ranking, and with a reference for each explainer’s own game', 18.5, GREY)
ax.plot([126, 1109], [1094, 1094], color='#D5E5E3', lw=1.4, zorder=2)
mark(150, 1143); txt(190, 1143, 'Occlusion + LIME', 23, NAVY, 'bold'); txt(717, 1143, 'Close agreement (ρ 0.84–0.96)', 21, TEAL, 'bold')
mark(150, 1208); txt(190, 1208, 'KernelSHAP, unregularised', 23, NAVY, 'bold'); txt(717, 1208, 'Close agreement (ρ 0.92–0.97)', 21, TEAL, 'bold')
mark(150, 1273, ok=False)
txt(190, 1273, 'Library default keeps 10 values per query: agreement falls to 0.40–0.62', 18.5, ORANGE)
txt(126, 1310, 'Check what an explainer estimates, and how it is configured', 16, GREY)

# ── test 2: transfer ──
box(1195, 956, 1102, 372)
txt(1228, 1008, 'TEST 2', 17, PURPLE, 'bold'); txt(1346, 1008, 'Transfer to unseen sentences', 31, NAVY, 'bold')
for x, w, s in ((1228, 318, 'Rank training features'), (1597, 260, 'Remove + refit'), (1906, 358, 'Test held-out retrieval')):
    chip(x, 1071, w, 71, s, PURPLE_L, '#DCD3EC', PURPLE, 19.5)
arrow(1552, 1107, 1591, 1107, PURPLE); arrow(1862, 1107, 1900, 1107, PURPLE)
mark(1246, 1183); txt(1284, 1183, 'Procrustes + tuned ridge CCA: beyond random and 5 matched controls', 18.5, NAVY)
mark(1246, 1236); txt(1284, 1236, 'Holds on news text from another corpus (NTREX-128)', 18.5, NAVY)
mark(1246, 1289, ok=False); txt(1284, 1289, 'Underfit / overfit settings: transfer weakens sharply', 18.5, NAVY)

# ── banner and footer ──
box(93, 1368, 2204, 110, fc=NAVY, ec=NAVY, r=16)
txt(1195, 1407, 'Exactness does not guarantee transfer.', 37, 'white', 'bold', 'center')
txt(1195, 1452, 'Test whether important features remain useful on unseen data.', 19.5, 'white', ha='center')
txt(93, 1512, 'Abiodun Modupe and Ebenezer Esenogho', 16, GREY)
txt(2297, 1512, 'Attribution results apply to linear TF-IDF pipelines.', 16, GREY, ha='right')

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('-o', '--out', default='MCA_Graphical_Abstract_Revised')
    a = ap.parse_args()
    fig.savefig(a.out + '.png', dpi=200, facecolor=BG)
    fig.savefig(a.out + '.pdf', facecolor=BG)
    print('wrote', a.out + '.png', a.out + '.pdf')
