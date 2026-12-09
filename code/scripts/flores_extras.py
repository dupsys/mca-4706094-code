#!/usr/bin/env python3
"""Corpus statistics, held-out P@k, CSLS distributions and retrieval examples
for the revised paper (Tables 1, 2, 6; Figs. 1, 10, 11, 12).

Reads the tuned-CCA results written by run_cca_tuned.py so that every split is
refitted with the configuration chosen on its own training rows; nothing is
re-selected here. Supervised Procrustes is refitted exactly as in
run_alignment_split. The P@1 values computed here must equal those stored in
the tuned-CCA file; the script checks this before writing.

usage: flores_extras.py <flores_cca_tuned.json> <adage_cca_tuned.json> <out.json>
"""
import importlib.util, json, os, re, sys, unicodedata, warnings
from collections import Counter
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
import numpy as np
from anisomorphism import LANGS, load_flores200, load_original_corpora
from anisomorphism.alignment import make_embeddings
from anisomorphism.utils import normalise_ref, procrustes, csls

spec = importlib.util.spec_from_file_location('rct', os.path.join(HERE, 'run_cca_tuned.py'))
rct = importlib.util.module_from_spec(spec); spec.loader.exec_module(rct)

KS = [1, 2, 5, 10, 20]


def tokens(s):
    """Lower-cased word tokens; punctuation (Unicode category P*) removed."""
    s = ''.join(' ' if unicodedata.category(ch).startswith('P') else ch for ch in s.lower())
    return s.split()


def corpus_stats(src, en):
    def side(sents):
        toks = [tokens(s) for s in sents]
        flat = [t for ts in toks for t in ts]
        cnt = Counter(flat)
        freqs = np.array(sorted(cnt.values(), reverse=True), float)
        ranks = np.arange(1, len(freqs) + 1)
        cum = np.cumsum(freqs) / freqs.sum()
        chars = {ch for s in sents for ch in s.lower() if unicodedata.category(ch).startswith('L')}
        lens = np.array([len(t) for t in toks], float)
        return {'tokens': int(len(flat)), 'types': int(len(cnt)),
                'ttr': len(cnt) / len(flat),
                'hapax_pct': 100 * sum(1 for v in cnt.values() if v == 1) / len(cnt),
                'mean_len': float(lens.mean()), 'sd_len': float(lens.std(ddof=1)),
                'letters': int(len(chars)),
                'zipf_r': float(np.corrcoef(np.log(ranks), np.log(freqs))[0, 1]),
                'cov50': int(np.searchsorted(cum, 0.5) + 1),
                'cov95': int(np.searchsorted(cum, 0.95) + 1),
                'lens': lens}
    a, b = side(src), side(en)
    r = float(np.corrcoef(a.pop('lens'), b.pop('lens'))[0, 1])
    return {'N': len(src), 'src': a, 'en': b, 'len_corr': r}


def rank_of_gold(sim, q):
    """Rank (0 = top) of the gold target, with argmax tie-breaking."""
    gold = sim[np.arange(len(q)), q][:, None]
    idx = np.arange(sim.shape[1])[None, :]
    return (sim > gold).sum(1) + ((sim == gold) & (idx < np.asarray(q)[:, None])).sum(1)


def split_rows(N, seed):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(N)
    n_te = max(2, int(round(0.2 * N)))
    return np.sort(perm[n_te:]), np.sort(perm[:n_te])


def spaces(X_raw, Z_raw, N, tr, chosen):
    Xn, _ = normalise_ref(X_raw.copy()); Zn, _ = normalise_ref(Z_raw.copy())
    W = procrustes(Xn[tr].T @ Zn[tr])
    S_proc = csls(Xn @ W, Zn)
    k, lam, w = chosen
    fit = rct.fit_cca(X_raw[tr], Z_raw[tr], int(k), float(lam))
    P, Q = rct.project(X_raw, Z_raw, fit, w)
    P, _ = normalise_ref(P); Q, _ = normalise_ref(Q)
    Wc = procrustes(P[tr].T @ Q[tr])
    S_cca = csls(P @ Wc, Q)
    return S_proc, S_cca


def evaluate(corpus, tuned, rng_seed=0):
    out = {}
    for lang, res in tuned.items():
        c = corpus[lang]
        X_raw, Z_raw, _, _, N = make_embeddings(c['src'], c['en'], lang)
        pk = {'procrustes': [], 'cca': []}
        for r in res['per_split']:
            tr, te = split_rows(N, r['seed'])
            S_proc, S_cca = spaces(X_raw, Z_raw, N, tr, r['chosen'])
            for m, S in (('procrustes', S_proc), ('cca', S_cca)):
                rk = rank_of_gold(S[te], te)
                pk[m].append({k: float(np.mean(rk < k)) for k in KS})
            # P@1 must match the stored value of this split
            assert abs(pk['procrustes'][-1][1] - r['p1_procrustes_test']) < 1e-12
            assert abs(pk['cca'][-1][1] - r['p1_cca_tuned_test']) < 1e-12
            if r['seed'] == 0:
                g = np.random.default_rng(rng_seed)
                csl = {}
                for m, S in (('procrustes', S_proc), ('cca', S_cca)):
                    sub = S[te]
                    gold = sub[np.arange(len(te)), te]
                    # 20 random non-gold targets per held-out query
                    cand = g.integers(0, N, size=(len(te), 20))
                    keep = cand != te[:, None]
                    rows = np.broadcast_to(np.arange(len(te))[:, None], cand.shape)
                    rand = sub[rows[keep], cand[keep]]
                    csl[m] = {'gold': gold.tolist(), 'random': rand.tolist()}
                rp, rc = rank_of_gold(S_proc[te], te), rank_of_gold(S_cca[te], te)
                top_p, top_c = S_proc[te].argmax(1), S_cca[te].argmax(1)
                both = int(((rp == 0) & (rc == 0)).sum()); only_c = int(((rp > 0) & (rc == 0)).sum())
                only_p = int(((rp == 0) & (rc > 0)).sum()); neither = int(((rp > 0) & (rc > 0)).sum())
                ex = None
                for i, q in enumerate(te):          # te is in corpus order
                    if rc[i] == 0 and rp[i] > 0:
                        ex = {'row': int(q), 'src': c['src'][q], 'gold': c['en'][q],
                              'cca_top1': c['en'][top_c[i]], 'cca_rank': int(rc[i]) + 1,
                              'proc_top1': c['en'][top_p[i]], 'proc_rank': int(rp[i]) + 1}
                        break
                miss = None
                for i, q in enumerate(te):
                    if rc[i] > 0 and rp[i] > 0:
                        miss = {'row': int(q), 'src': c['src'][q], 'gold': c['en'][q],
                                'cca_top1': c['en'][top_c[i]], 'cca_rank': int(rc[i]) + 1,
                                'proc_top1': c['en'][top_p[i]], 'proc_rank': int(rp[i]) + 1}
                        break
                split0 = {'n_test': int(len(te)), 'both': both, 'only_cca': only_c,
                          'only_procrustes': only_p, 'neither': neither,
                          'example_cca_only': ex, 'example_both_miss': miss,
                          'csls': csl, 'chosen': r['chosen']}
        agg = {m: {str(k): float(np.mean([d[k] for d in pk[m]])) for k in KS} for m in pk}
        sd = {m + '_sd': {str(k): float(np.std([d[k] for d in pk[m]], ddof=1)) for k in KS} for m in pk}
        out[lang] = {'N': N, 'K': len(res['per_split']), 'pk': {**agg, **sd}, 'split0': split0}
        print(lang, 'P@k cca', {k: round(100 * v, 1) for k, v in agg['cca'].items()},
              'proc', {k: round(100 * v, 1) for k, v in agg['procrustes'].items()},
              'split0 both/onlyCCA/onlyProc/neither', both, only_c, only_p, neither, flush=True)
    return out


if __name__ == '__main__':
    ft, at, outp = sys.argv[1:4]
    flores = load_flores200('both')
    orig = load_original_corpora(os.path.join(HERE, '..', '..', 'data', 'yoruba_adages', 'Yoruba_adage.xlsx'))
    result = {'stats_flores': {l: corpus_stats(flores[l]['src'], flores[l]['en']) for l in LANGS},
              'stats_adage': corpus_stats(orig['yoruba']['src'], orig['yoruba']['en'])}
    for l in LANGS:
        s = result['stats_flores'][l]
        print(l, s['N'], 'tok', s['src']['tokens'], s['en']['tokens'], 'ttr %.3f' % s['src']['ttr'],
              'len %.1f' % s['src']['mean_len'], 'letters', s['src']['letters'])
    s = result['stats_adage']; print('adage', s['N'], s['src']['tokens'], s['en']['tokens'], s['src']['cov50'], s['en']['cov50'])
    result['flores'] = evaluate(flores, json.load(open(ft)))
    result['adage'] = evaluate({'yoruba': orig['yoruba']}, json.load(open(at)))
    json.dump(result, open(outp, 'w'), indent=1, ensure_ascii=False)
    print('wrote', outp)
