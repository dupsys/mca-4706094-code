#!/usr/bin/env python3
"""Marked revision: every added or revised passage in red, deleted text removed.

Regenerate after any edit of manuscriptUpdatedV2.tex (run from the project root):

  latexdiff --math-markup=whole --config="PICTUREENV=(?:picture|DIFnomarkup|tabular|tabularx|tabular\*)[\w\d*@]*" \
      main.tex manuscriptUpdatedV2.tex > /tmp/raw_diff.tex
  python3 code/scripts/make_marked_manuscript.py /tmp/raw_diff.tex manuscriptUpdatedV2_marked.tex \
      main.tex manuscriptUpdatedV2.tex
  latexmk -pdf manuscriptUpdatedV2_marked.tex

New or changed tables and figures are listed in the code (marked red as a whole);
add a label there when another table or figure changes."""
import re, sys
src, out = sys.argv[1], sys.argv[2]
s = open(src).read()
i = s.index(r'\begin{document}')
pre, body = s[:i], s[i:]
n0 = len(re.findall(r'\\DIFdelbegin', body))
body = re.sub(r'\\DIFdelbeginFL.*?\\DIFdelendFL\s?', '', body, flags=re.S)
body = re.sub(r'\\DIFdelbegin.*?\\DIFdelend\s?', '', body, flags=re.S)
assert not re.search(r'\\DIFdel(FL)?\{', body), 'stray deletion outside a block'
pre += r"""
%% V2 marked copy: every added or revised passage in red; deleted text removed.
\RequirePackage{xcolor}
\renewcommand{\DIFadd}[1]{{\protect\color{red}#1}}
\renewcommand{\DIFaddFL}[1]{{\protect\color{red}#1}}
\renewcommand{\DIFdel}[1]{}
\renewcommand{\DIFdelFL}[1]{}
\newcommand{\Vmark}{\color{red}}
"""
s = pre + body
for lab in ('tab:corpus', 'tab:estimands', 'tab:faith', 'tab:matched', 'tab:ntrex', 'tab:flips', 'tab:inductive', 'tab:diacritic', 'tab:variants', 'tab:absence'):
    k = s.index(r'\label{' + lab + '}'); b = s.rindex(r'\begin{table}', 0, k)
    e = s.index(']', b) + 1
    s = s[:e] + r'\Vmark' + s[e:]
# every figure was regenerated in V2 (new data for Figures 3-5, body-text font for all)
for lab in ('fig:xai_example', 'fig:xai_categories', 'fig:xai_deletion', 'fig:xai_topk', 'fig:xai_regsweep', 'fig:train_test'):
    k = s.index(r'\label{' + lab + '}'); b = s.rindex(r'\begin{figure}', 0, k); e = s.index(']', b) + 1
    s = s[:e] + r'\Vmark\setlength{\fboxsep}{0pt}\setlength{\fboxrule}{1pt}' + s[e:]
    g = s.index(r'\includegraphics', e); ge = s.index('}', s.index('{', g)) + 1
    s = s[:g] + r'\fcolorbox{red}{white}{' + s[g:ge] + '}' + s[ge:]
open(out, 'w').write(s)
print('deleted blocks removed:', n0)

# ── preamble items latexdiff does not mark (MDPI keeps them before \begin{document}) ──
import difflib
def grab(text, cmd):
    k = text.index('\\' + cmd + '{'); j = k + len(cmd) + 2; depth = 1
    while depth:
        depth += {'{': 1, '}': -1}.get(text[j], 0); j += 1
    return text[k:j], text[k + len(cmd) + 2:j - 1]
old_tex, new_tex = open(sys.argv[3]).read(), open(sys.argv[4]).read()
s = open(out).read()
pre_end = s.index(r'\begin{document}')
# abstract: red for inserted or replaced words (word-level diff)
_, a_old = grab(old_tex, 'abstract'); full_new, a_new = grab(new_tex, 'abstract')
o, n = a_old.split(), a_new.split()
parts = []
for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=o, b=n, autojunk=False).get_opcodes():
    words = ' '.join(n[j1:j2])
    if not words:
        continue
    parts.append(words if tag == 'equal' else r'\textcolor{red}{' + words + '}')
marked_abs = r'\abstract{' + ' '.join(parts) + '}'
k = s.rindex(full_new, 0, pre_end)            # the live \abstract{...} line, not the %DIF comment
s = s[:k] + marked_abs + s[k + len(full_new):]
# citation-box title: corrected as a whole
full_tc, tc = grab(new_tex, 'TitleCitation')
k = s.rindex(full_tc, 0, s.index(r'\begin{document}'))
s = s[:k] + r'\TitleCitation{\textcolor{red}{' + tc + '}}' + s[k + len(full_tc):]
s = s.replace(r'\RequirePackage{xcolor}', '', 1)
s = r'\PassOptionsToPackage{dvipsnames}{xcolor}' + '\n' + s
open(out, 'w').write(s)
print('abstract: %d of %d words marked' % (sum(len(p.split()) for p in parts if p.startswith(r'\textcolor')), len(n)))
