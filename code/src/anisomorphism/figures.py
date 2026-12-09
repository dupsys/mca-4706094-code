"""Figure generation (notebook Revision R7).

Regenerates the two figures that carried the old "AI" label for the anisotropy
index, which the manuscript renames to a calligraphic A. fig8 is a rebuild
rather than a regeneration: no code in the originally released material
produced the published rendering.
"""
import os

import numpy as np
import matplotlib
import matplotlib.pyplot as plt

from .corpora import LANGS
from .utils import normalise
from .alignment import make_embeddings

SHORT = {'yoruba': 'Yor.', 'isizulu': 'Zulu', 'hausa': 'Hau.',
         'amharic': 'Amh.', 'swahili': 'Swa.', 'igbo': 'Igbo'}


def _style():
    plt.rcParams.update({'font.size': 9, 'pdf.fonttype': 42, 'ps.fonttype': 42})


def fig_aniso_heatmap(results, out_path, langs=None):
    """Anisomorphism metric heatmap; anisotropy rows use the rank-aware A_eff,
    because the lambda_min form is identically 1 for every space at N < d."""
    langs = langs or LANGS
    keys = ['delta_iso', 'delta_spec', 'ai_src_eff', 'ai_en_eff',
            'ai_gap_eff', 'er_ratio', 'd_gh']
    labels = [r'$\Delta_{\mathrm{iso}}$', r'$\delta_{\mathrm{spec}}$',
              r'$\mathcal{A}(\mathrm{src})$', r'$\mathcal{A}(\mathrm{en})$',
              r'$|\Delta\mathcal{A}|$', r'EffRank ratio', r'$d_{GH}^{(5)}$']
    mat = np.array([[results[l]['aniso'][k] for k in keys] for l in langs])
    rng = mat.max(axis=0, keepdims=True) - mat.min(axis=0, keepdims=True)
    norm = (mat - mat.min(axis=0, keepdims=True)) / (rng + 1e-10)

    _style()
    fig, ax = plt.subplots(figsize=(11, 4))
    im = ax.imshow(norm.T, aspect='auto', cmap='YlOrRd', vmin=0, vmax=1)
    plt.colorbar(im, ax=ax).set_label('Normalised value (per metric)')
    ax.set_xticks(range(len(langs)))
    ax.set_xticklabels([l.capitalize() for l in langs])
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    for i in range(len(langs)):
        for j in range(len(labels)):
            ax.text(i, j, f'{mat[i, j]:.3f}', ha='center', va='center', fontsize=7,
                    color='white' if norm[i, j] > 0.6 else 'black')
    ax.set_title('Anisomorphism metric heatmap (raw values annotated, colour = normalised per metric)\n'
                 r'Darker = more anisomorphic in that dimension; $\mathcal{A}$ is the rank-aware anisotropy index')
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    return out_path


def fig_spectral(results, corpora, out_path, langs=None, k_sv=60):
    """(A) singular-value profiles, (B) A(source) vs A(English),
    (C) check of the spectral bound Delta_iso >= delta_spec^2 (Prop. A1).
    Panel B uses the rank-aware A, since the lambda_min form gives A == 1 at
    N < d. (Revision V2: panel C previously plotted the false anisotropy bound.)"""
    langs = langs or LANGS
    col = plt.cm.viridis(np.linspace(0.05, 0.85, len(langs)))
    _style()
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9))

    ax = axes[0]
    for i, l in enumerate(langs):
        c = corpora[l]
        X_raw, Z_raw, _, _, _ = make_embeddings(c['src'], c['en'], l)
        sx = np.linalg.svd(normalise(X_raw.copy()), compute_uv=False)
        ax.plot(np.arange(1, min(k_sv, len(sx)) + 1), sx[:k_sv] / sx[0],
                color=col[i], lw=1.4, label=SHORT[l])
        if l == langs[0]:
            sz = np.linalg.svd(normalise(Z_raw.copy()), compute_uv=False)
            ax.plot(np.arange(1, min(k_sv, len(sz)) + 1), sz[:k_sv] / sz[0],
                    color='black', lw=1.6, ls='--', label=f'English ({SHORT[l]} pair)')
    ax.set_yscale('log')
    ax.set_xlabel('Singular value index')
    ax.set_ylabel(r'$\sigma_i/\sigma_1$ (log scale)')
    ax.set_title(r'(A) Singular-value profiles $\rightarrow$ $\delta_{\mathrm{spec}}$')
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.3)

    x = np.arange(len(langs))
    w = 0.38
    ax = axes[1]
    ax.bar(x - w / 2, [results[l]['aniso']['ai_src_eff'] for l in langs], w,
           label=r'$\mathcal{A}$(source)', color='#c0392b')
    ax.bar(x + w / 2, [results[l]['aniso']['ai_en_eff'] for l in langs], w,
           label=r'$\mathcal{A}$(English)', color='#2980b9')
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[l] for l in langs])
    ax.set_ylabel(r'Anisotropy index $\mathcal{A}$')
    ax.set_ylim(0, 1)
    ax.set_title(r'(B) $\mathcal{A}$: source vs. English')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis='y')

    ax = axes[2]
    d_iso = np.array([results[l]['aniso']['delta_iso'] for l in langs])
    lb = np.array([results[l]['aniso']['lb'] for l in langs])
    ax.bar(x - w / 2, d_iso, w, label=r'$\Delta_{\mathrm{iso}}$ (measured)', color='#34495e')
    ax.bar(x + w / 2, lb, w, label=r'$\delta_{\mathrm{spec}}^2$ (Prop. A1)', color='#95a5a6')
    ax.set_yscale('log')
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[l] for l in langs])
    ax.set_ylabel('Value (log scale)')
    ax.set_title(r'(C) Bound holds: LB $\leq \Delta_{\mathrm{iso}}$')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis='y')

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    return out_path, bool(np.all(lb <= d_iso))
