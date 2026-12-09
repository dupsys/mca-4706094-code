"""Figure font for the paper (Revision V2, reviewer 3 #9: figures in the body-text font).

The MDPI template sets the body in Palatino (mathpazo / ppl). TeX Gyre Pagella is the
free Palatino clone shipped with TeX Live; it is registered here from the local TeX Live
tree (or any path in $PAGELLA_DIR) and embedded in the PDFs as TrueType (fonttype 42).
"""
import glob, os
import matplotlib
from matplotlib import font_manager as fm

FAMILY = 'TeX Gyre Pagella'


def use_body_font():
    dirs = [os.environ.get('PAGELLA_DIR', '')] + glob.glob(os.path.expanduser(
        '~/texlive/*/texmf-dist/fonts/opentype/public/tex-gyre')) + glob.glob(
        '/usr/share/texlive/texmf-dist/fonts/opentype/public/tex-gyre') + glob.glob(
        '/usr/share/texmf/fonts/opentype/public/tex-gyre')
    files = [f for d in dirs if d for f in glob.glob(os.path.join(d, 'texgyrepagella-*.otf'))]
    if not files:
        raise RuntimeError('TeX Gyre Pagella not found; set PAGELLA_DIR')
    for f in files:
        fm.fontManager.addfont(f)
    matplotlib.rcParams.update({'font.family': FAMILY, 'pdf.fonttype': 42, 'ps.fonttype': 42,
                                'mathtext.fontset': 'custom', 'mathtext.rm': FAMILY,
                                'mathtext.it': FAMILY + ':italic', 'mathtext.bf': FAMILY + ':bold'})
