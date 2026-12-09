#!/usr/bin/env python3
"""Word-level audit of diacritic marking in FLORES-200 (Revision V2; reviewers 1, 2 #6, 3 #7).

Stripping combining marks (Unicode Mn after NFD, as run_xai_ablation.strip_diacritics)
raises held-out Yoruba P@1 by about 18 points. The paper attributed this to inconsistent
tone marking on sentence-level counts only. This audit works at the level of words:

  * word types are grouped by their stripped form (the key); a key with two or more
    distinct marked forms is a MERGE: stripping makes those forms identical
  * coverage: share of types, tokens and sentences involved in merges
  * what separates the variants of a merged key: tone marks only (U+0300 grave,
    U+0301 acute, U+0304 macron), dots below only (U+0323), both, or one variant fully
    unmarked against a marked one
  * a translation heuristic, not a linguistic judgement: for each pair of variants
    that each occur at least MIN_OCC times, the English content word most associated
    with each variant (count in its sentences, weighted by 1/sqrt(document frequency));
    the same word for both suggests one lexeme marked in two ways (stripping merges
    variants of one word), different words suggest distinct words (stripping destroys
    a distinction)
  * sentence-level marking density (share of vowels carrying a tone mark), whose
    spread shows whether sentences are marked to a similar degree
  * a review sheet of the most frequent merged keys, with variants, counts, the
    heuristic label and example sentence pairs, for native-speaker review

usage: run_diacritic_audit.py [--langs yoruba igbo] -o runs/diacritic_audit/
"""
import argparse, collections, csv, json, math, os, re, sys, unicodedata
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
sys.path.insert(0, HERE)

TONE = {'̀', '́', '̄'}
DOT = {'̣'}
MIN_OCC = 3
VOWELS = set('aeiouAEIOU')
STOP = set("""the a an and or of to in on for with by from at as is are was were be been this that
these those it its their there which who whom whose what when where how than then also not no
but if so such can could may might will would should has have had into about over after before
more most other some any each all both between during under while one two three said says""".split())


def strip(s):
    return unicodedata.normalize('NFC', ''.join(c for c in unicodedata.normalize('NFD', s)
                                                  if unicodedata.category(c) != 'Mn'))


def tokens(s):
    out = []
    for w in unicodedata.normalize('NFC', s).lower().split():
        w = ''.join(c for c in w if not unicodedata.category(c).startswith(('P', 'S')))
        if w and any(unicodedata.category(c).startswith('L') for c in w):
            out.append(w)
    return out


def marks(w):
    return [c for c in unicodedata.normalize('NFD', w) if unicodedata.category(c) == 'Mn']


def difference(v1, v2):
    """How two variants of one key differ: compare their combining marks per base letter."""
    def per_base(w):
        seq, cur = [], None
        for c in unicodedata.normalize('NFD', w):
            if unicodedata.category(c) == 'Mn':
                if cur is None:                 # mark with no base letter (stray combining mark)
                    cur = ['', set()]; seq.append(cur)
                cur[1].add(c)
            else:
                cur = [c, set()]; seq.append(cur)
        return seq
    a, b = per_base(v1), per_base(v2)
    if not marks(v1) or not marks(v2):
        return 'marked_vs_unmarked'
    diff = set()
    for (_, ma), (_, mb) in zip(a, b):
        diff |= ma ^ mb
    if diff and diff <= TONE:
        return 'tone_only'
    if diff and diff <= DOT:
        return 'dot_only'
    return 'tone_and_dot'


def density(s):
    nfd = unicodedata.normalize('NFD', s)
    vow = sum(1 for c in nfd if c in VOWELS)
    tone = sum(1 for c in nfd if c in TONE)
    return tone / vow if vow else 0.0


def audit(lang, src, en):
    toks = [tokens(s) for s in src]
    en_toks = [set(w for w in tokens(e) if len(w) > 3 and w not in STOP) for e in en]
    df_en = collections.Counter(w for s in en_toks for w in s)
    form_count = collections.Counter(w for s in toks for w in s)
    by_key = collections.defaultdict(collections.Counter)
    for w, c in form_count.items():
        by_key[strip(w)][w] = c
    merged = {k: v for k, v in by_key.items() if len(v) >= 2}
    merged_forms = {w for v in merged.values() for w in v}
    n_types, n_tok = len(form_count), sum(form_count.values())
    tok_merged = sum(c for w, c in form_count.items() if w in merged_forms)
    sent_merged = sum(1 for s in toks if any(w in merged_forms for w in s))
    sent_two_variants = 0                 # sentences pairs: same key, different forms, in different sentences
    occ = collections.defaultdict(list)
    for i, s in enumerate(toks):
        for w in set(s):
            occ[w].append(i)

    def dominant(w):
        cnt = collections.Counter(x for i in occ[w] for x in en_toks[i])
        if not cnt:
            return None
        return max(cnt, key=lambda x: cnt[x] / math.sqrt(df_en[x]))

    classes = collections.Counter()
    class_tokens = collections.Counter()
    heur = collections.Counter()
    heur_tokens = collections.Counter()
    review = []
    for key, var in sorted(merged.items(), key=lambda kv: -sum(kv[1].values())):
        forms = [w for w, _ in var.most_common()]
        for i in range(len(forms)):
            for j in range(i + 1, len(forms)):
                v1, v2 = forms[i], forms[j]
                cl = difference(v1, v2)
                classes[cl] += 1
                class_tokens[cl] += var[v1] + var[v2]
                if var[v1] >= MIN_OCC and var[v2] >= MIN_OCC:
                    d1, d2 = dominant(v1), dominant(v2)
                    lab = 'same_english' if d1 and d1 == d2 else 'different_english'
                    heur[lab] += 1; heur_tokens[lab] += var[v1] + var[v2]
                else:
                    d1 = d2 = None; lab = 'too_rare'
                if len(review) < 150 and lab != 'too_rare':
                    ex1, ex2 = occ[v1][0], occ[v2][0]
                    review.append({'key': key, 'variant_1': v1, 'count_1': var[v1], 'variant_2': v2,
                                   'count_2': var[v2], 'difference': cl, 'english_1': d1, 'english_2': d2,
                                   'heuristic': lab, 'example_1_src': src[ex1], 'example_1_en': en[ex1],
                                   'example_2_src': src[ex2], 'example_2_en': en[ex2],
                                   'native_speaker_judgement': ''})
    dens = [density(s) for s in src]
    q = lambda p: sorted(dens)[int(p * (len(dens) - 1))]
    return {'lang': lang, 'n_sentences': len(src), 'n_types': n_types, 'n_tokens': n_tok,
            'merged_keys': len(merged), 'merged_types': len(merged_forms),
            'merged_type_share': len(merged_forms) / n_types, 'merged_token_share': tok_merged / n_tok,
            'merged_sentence_share': sent_merged / len(src),
            'variant_pairs_by_difference': dict(classes), 'variant_pair_tokens_by_difference': dict(class_tokens),
            'heuristic_pairs': dict(heur), 'heuristic_pair_tokens': dict(heur_tokens), 'min_occ': MIN_OCC,
            'tone_density_quantiles': {p: q(p) for p in (0.05, 0.25, 0.5, 0.75, 0.95)},
            'unmarked_sentence_share': sum(d == 0 for d in dens) / len(dens),
            'top_merged': [{'key': k, 'variants': dict(v)} for k, v in
                           sorted(merged.items(), key=lambda kv: -sum(kv[1].values()))[:25]]}, review


if __name__ == '__main__':
    from run_xai_exact import load
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--langs', nargs='*', default=['yoruba', 'igbo'])
    ap.add_argument('-o', '--out', required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    res = {}
    for lang in a.langs:
        src, en = load('flores', lang)
        r, review = audit(lang, src, en)
        res[lang] = r
        with open(os.path.join(a.out, f'{lang}_review_sheet.tsv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(review[0]), delimiter='\t')
            w.writeheader(); w.writerows(review)
        print(f"{lang}: merged types {100*r['merged_type_share']:.1f}%  tokens {100*r['merged_token_share']:.1f}%  "
              f"sentences {100*r['merged_sentence_share']:.1f}%  pairs by difference {r['variant_pairs_by_difference']}  "
              f"heuristic (pairs, >= {MIN_OCC} occ.) {r['heuristic_pairs']}  tokens {r['heuristic_pair_tokens']}  "
              f"tone density q05/q50/q95 {r['tone_density_quantiles'][0.05]:.2f}/{r['tone_density_quantiles'][0.5]:.2f}/"
              f"{r['tone_density_quantiles'][0.95]:.2f}  unmarked sentences {100*r['unmarked_sentence_share']:.1f}%")
    json.dump(res, open(os.path.join(a.out, 'audit.json'), 'w'), indent=1, ensure_ascii=False)
    print('wrote', a.out)
