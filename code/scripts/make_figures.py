#!/usr/bin/env python3
"""Regenerate the two figures that carried the old "AI" label."""
import argparse, json, os, sys, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import matplotlib
matplotlib.use('Agg')
from anisomorphism import load_original_corpora
from anisomorphism.figures import fig_aniso_heatmap, fig_spectral

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('-i', '--results', default='results/results_split.json')
    ap.add_argument('-o', '--out-dir', default='paper/figs')
    a = ap.parse_args()
    res = json.load(open(a.results))
    p1 = fig_aniso_heatmap(res, os.path.join(a.out_dir, 'fig2_aniso_heatmap.pdf'))
    print(f'wrote {p1}')
    p2, holds = fig_spectral(res, load_original_corpora(),
                             os.path.join(a.out_dir, 'fig8_spectral.pdf'))
    print(f'wrote {p2}')
    print(f'bound holds for all six pairs: {holds}')
