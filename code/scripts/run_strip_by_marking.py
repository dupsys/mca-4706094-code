#!/usr/bin/env python3
"""Where does the gain from stripping diacritics come from? (Revision V2; reviewers 1, 2 #6, 3 #7)

Two data-driven tests of the inconsistent-marking explanation, neither of which needs a
judgement about individual words:

 (1) Concentration. For every merged key (run_diacritic_audit.py) whose most frequent
     form carries tone marks, the tokens of its fully unmarked form are located: in
     sentences with no tone mark at all, or in marked sentences. If unmarked forms are
     omissions by translators who did not mark tones, they concentrate in the unmarked
     sentences; if they are distinct (mid-tone) words, they occur in marked sentences
     at about the rate of all tokens.
 (2) Per-query gain. On every split (train-only preprocessing, as run_xai_ablation.py),
     held-out correctness of Procrustes and ridge CCA with and without stripping, per
     query, grouped by the tone-mark density of the query sentence. Stripping also
     re-fits the vocabulary on stripped training rows, so this is the full effect.

usage: TFIDF_DIM=1000 RUNS=runs_d1000 run_strip_by_marking.py [--langs yoruba igbo] [-k 15] -o out.json
"""
import argparse, collections, json, os, sys, time, warnings
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
sys.path.insert(0, HERE)
import numpy as np
from run_diacritic_audit import tokens, strip, marks, density, TONE

BINS = [(-1, 0.0, 'unmarked'), (0.0, 0.3, 'sparse'), (0.3, 2.0, 'dense')]


def concentration(src):
    toks = [tokens(s) for s in src]
    unmarked_sent = np.array([density(s) == 0 for s in src])
    form_cnt = collections.Counter(w for s in toks for w in s)
    by_key = collections.defaultdict(collections.Counter)
    for w, c in form_cnt.items():
        by_key[strip(w)][w] = c
    in_unm = in_mark = 0
    for key, var in by_key.items():
        if len(var) < 2:
            continue
        top = var.most_common(1)[0][0]
        if not any(c in TONE for c in marks(top)):
            continue
        bare = key if key in var else None            # the fully unmarked form
        if bare is None or bare == top:
            continue
        for i, s in enumerate(toks):
            n = sum(1 for w in s if w == bare)
            if n:
                if unmarked_sent[i]:
                    in_unm += n
                else:
                    in_mark += n
    all_unm = sum(len(t) for t, u in zip(toks, unmarked_sent) if u)
    all_tok = sum(len(t) for t in toks)
    return {'unmarked_sentence_share': float(unmarked_sent.mean()),
            'token_share_in_unmarked_sentences': all_unm / all_tok,
            'bare_forms_of_marked_words_tokens': in_unm + in_mark,
            'bare_forms_share_in_unmarked_sentences': in_unm / max(in_unm + in_mark, 1)}


def per_query(lang, seed, src, en):
    from anisomorphism.alignment import make_embeddings_train, split_indices, _row_unit
    from anisomorphism.utils import normalise_ref, csls
    from anisomorphism import explain as ex
    from run_ridge_xai import ridge_setting
    from run_xai_ablation import strip_diacritics
    tr, te = split_indices(len(src), seed)
    setting, _ = ridge_setting(lang, seed)
    out = {}
    for name, s_src in (('orig', src), ('strip', [strip_diacritics(s) for s in src])):
        E = make_embeddings_train(s_src, en, lang, tr)
        W = ex.fit_procrustes(E['X'], E['Z'], tr)
        okp = csls(E['X'] @ W, E['Z'])[te].argmax(1) == te
        fit = ex.fit_ridge_cca_procrustes(E['X_raw'], E['Z_raw'], tr, *setting)
        okr = csls(fit['P'] @ fit['W'], fit['Q'])[te].argmax(1) == te
        out[name] = {'procrustes': okp, 'ridge': okr}
    dens = np.array([density(src[q]) for q in te])
    res = {'seed': seed, 'n_test': int(len(te)), 'bins': {}}
    for lo, hi, lab in BINS:
        sel = (dens > lo) & (dens <= hi) if lo >= 0 else dens == 0
        res['bins'][lab] = {'n': int(sel.sum())}
        for m in ('procrustes', 'ridge'):
            res['bins'][lab][m] = {'orig': float(out['orig'][m][sel].mean()) if sel.any() else None,
                                   'strip': float(out['strip'][m][sel].mean()) if sel.any() else None,
                                   'gain_queries': int(out['strip'][m][sel].sum() - out['orig'][m][sel].sum())}
    for m in ('procrustes', 'ridge'):
        res[m] = {'orig': float(out['orig'][m].mean()), 'strip': float(out['strip'][m].mean())}
    return res


if __name__ == '__main__':
    from run_xai_exact import load
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--langs', nargs='*', default=['yoruba', 'igbo'])
    ap.add_argument('-k', '--splits', type=int, default=15)
    ap.add_argument('-o', '--out', required=True)
    a = ap.parse_args()
    res = {}
    for lang in a.langs:
        src, en = load('flores', lang)
        conc = concentration(src)
        runs = [per_query(lang, s, src, en) for s in range(a.splits)]
        agg = {}
        for _, _, lab in BINS:
            n = sum(r['bins'][lab]['n'] for r in runs)
            agg[lab] = {'n_queries': n, 'share': n / sum(r['n_test'] for r in runs)}
            for m in ('procrustes', 'ridge'):
                g = sum(r['bins'][lab][m]['gain_queries'] for r in runs)
                orig = [r['bins'][lab][m]['orig'] for r in runs if r['bins'][lab][m]['orig'] is not None]
                strp = [r['bins'][lab][m]['strip'] for r in runs if r['bins'][lab][m]['strip'] is not None]
                agg[lab][m] = {'gain_queries': g, 'p1_orig': float(np.average(orig, weights=[r['bins'][lab]['n'] for r in runs if r['bins'][lab]['n']])) if orig else None,
                               'p1_strip': float(np.average(strp, weights=[r['bins'][lab]['n'] for r in runs if r['bins'][lab]['n']])) if strp else None}
        tot = {m: sum(agg[lab][m]['gain_queries'] for _, _, lab in BINS) for m in ('procrustes', 'ridge')}
        for _, _, lab in BINS:
            for m in ('procrustes', 'ridge'):
                agg[lab][m]['share_of_total_gain'] = agg[lab][m]['gain_queries'] / tot[m] if tot[m] else None
        res[lang] = {'concentration': conc, 'by_marking': agg, 'per_split': runs}
        print(f"{lang}: unmarked sentences {100*conc['unmarked_sentence_share']:.1f}% ({100*conc['token_share_in_unmarked_sentences']:.1f}% of tokens); "
              f"bare forms of normally marked words: {conc['bare_forms_of_marked_words_tokens']} tokens, "
              f"{100*conc['bare_forms_share_in_unmarked_sentences']:.1f}% of them in unmarked sentences", flush=True)
        for _, _, lab in BINS:
            x = agg[lab]
            print(f"   {lab:<9} {100*x['share']:5.1f}% of queries | " + '  '.join(
                f"{m}: P@1 {100*x[m]['p1_orig']:.1f} -> {100*x[m]['p1_strip']:.1f}, {100*(x[m]['share_of_total_gain'] or 0):.0f}% of gain"
                for m in ('procrustes', 'ridge') if x[m]['p1_orig'] is not None), flush=True)
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    json.dump(res, open(a.out, 'w'), indent=1)
    print('wrote', a.out)
