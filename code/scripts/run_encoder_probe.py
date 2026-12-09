#!/usr/bin/env python3
"""Approximate probe: does content that TF-IDF attributes highly matter to LaBSE?
(Revision V2; reviewer 1.) Labelled APPROXIMATE throughout: an encoder has no exact
decomposition over words, so this measures agreement between two different things.

For held-out queries of a FLORES-200 split (train-only TF-IDF, supervised Procrustes):
  * word-level TF-IDF attribution: the exact phi_a of the gold pair (paper Eq. 5) over
    the n-grams PRESENT in the query, assigned to the whitespace words that contain
    them (char_wb n-grams live inside one padded word; an n-gram occurring in several
    words is split by occurrence count). Absent n-grams cannot be assigned to words.
  * LaBSE word occlusion: drop in the cosine between the LaBSE embedding of the query
    and that of its gold English translation when the word is deleted (no mapping;
    LaBSE is used as released).
  * agreement: Spearman correlation between the two word rankings, per query
  * deletion: drop in LaBSE gold cosine and change in gold rank (CSLS over the 2009
    cached target embeddings, r_S held at its unperturbed value) after deleting the
    3 words with the largest TF-IDF attribution, 3 random words (R_RANDOM draws), and,
    as an upper reference, the 3 words with the largest LaBSE occlusion.

usage: HF_HUB_OFFLINE=1 TFIDF_DIM=1000 run_encoder_probe.py [--langs ...] [--seed 0] [--n-queries 50] -o out.json
"""
import argparse, json, os, sys, time, warnings
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
sys.path.insert(0, HERE)
import numpy as np

ROOT = os.path.join(HERE, '..', '..')
TOP_W, R_RANDOM = 3, 20


def word_attribution(sentence, names, phi, present, prep):
    words = prep(sentence).split()
    padded = [' ' + w + ' ' for w in words]
    att = np.zeros(len(words))
    for a in np.flatnonzero(present):
        g = names[a]
        cnt = np.array([p.count(g) for p in padded], float)
        if cnt.sum() > 0:
            att += phi[a] * cnt / cnt.sum()
    return att


def main(langs, seed, n_queries):
    import torch
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
    from scipy.stats import spearmanr
    from anisomorphism.alignment import make_embeddings_train, split_indices
    from anisomorphism import explain as ex
    from run_xai_exact import load
    import encoders_local as el
    enc = el.labse()
    out = {'seed': seed, 'n_queries': n_queries, 'top_words': TOP_W, 'R_RANDOM': R_RANDOM, 'langs': {}}
    for lang in langs:
        t0 = time.time()
        src, en = load('flores', lang)
        tr, te = split_indices(len(src), seed)
        E = make_embeddings_train(src, en, lang, tr)
        names = list(E['vec_x'].get_feature_names_out())
        prep = E['vec_x'].build_preprocessor()
        W = ex.fit_procrustes(E['X'], E['Z'], tr)
        Xs = np.load(os.path.join(ROOT, 'runs', 'encoders', f'labse_flores_{lang}_src.npy')).astype(float)
        Zt = np.load(os.path.join(ROOT, 'runs', 'encoders', f'labse_flores_{lang}_en.npy')).astype(float)
        Xs /= np.linalg.norm(Xs, axis=1, keepdims=True); Zt /= np.linalg.norm(Zt, axis=1, keepdims=True)
        C = Xs @ Zt.T
        rS = np.mean(np.sort(C, axis=0)[-5:, :], axis=0)
        rng = np.random.default_rng(40_000 + seed)
        queries = np.sort(rng.choice(te, size=n_queries, replace=False))
        rows = []

        def gold_stats(sentences, q):
            e = enc(sentences)
            e /= np.linalg.norm(e, axis=1, keepdims=True)
            c = e @ Zt.T
            rT = np.mean(np.sort(c, axis=1)[:, -5:], axis=1, keepdims=True)
            s = 2 * c - rT - rS[None, :]
            return c[:, q], (s > s[:, [q]]).sum(1) + 1

        for q in queries:
            q = int(q)
            toks = src[q].split()
            phi = ex.procrustes_attribution(E['X'][q], E['Z'][q], W)[0]
            att = word_attribution(src[q], names, phi, E['X_raw'][q] > 0, prep)
            n = len(toks)
            if n < TOP_W + 2 or len(att) != n:
                continue
            variants = [src[q]] + [' '.join(toks[:i] + toks[i + 1:]) for i in range(n)]
            cos, rank = gold_stats(variants, q)
            occl = cos[0] - cos[1:]
            rho = spearmanr(att, occl).correlation
            def deleted(idx):
                keep = [t for i, t in enumerate(toks) if i not in set(idx)]
                return ' '.join(keep)
            top_tfidf = np.argsort(-att)[:TOP_W]; top_labse = np.argsort(-occl)[:TOP_W]
            rand = [rng.choice(n, size=TOP_W, replace=False) for _ in range(R_RANDOM)]
            c2, r2 = gold_stats([deleted(top_tfidf), deleted(top_labse)] + [deleted(r) for r in rand], q)
            rows.append({'q': q, 'n_words': n, 'rho': None if np.isnan(rho) else float(rho),
                         'base_cos': float(cos[0]), 'base_rank': int(rank[0]),
                         'drop_top_tfidf': float(cos[0] - c2[0]), 'drop_top_labse': float(cos[0] - c2[1]),
                         'drop_random': float(np.mean(cos[0] - c2[2:])),
                         'rank_top_tfidf': int(r2[0]), 'rank_top_labse': int(r2[1]),
                         'rank_random_median': float(np.median(r2[2:]))})
        rho = np.array([r['rho'] for r in rows if r['rho'] is not None])
        d_t = np.array([r['drop_top_tfidf'] for r in rows]); d_r = np.array([r['drop_random'] for r in rows])
        d_l = np.array([r['drop_top_labse'] for r in rows])
        from scipy.stats import wilcoxon
        summ = {'n': len(rows), 'rho_mean': float(rho.mean()), 'rho_median': float(np.median(rho)),
                'rho_positive_share': float((rho > 0).mean()),
                'drop_top_tfidf_mean': float(d_t.mean()), 'drop_random_mean': float(d_r.mean()),
                'drop_top_labse_mean': float(d_l.mean()),
                'tfidf_vs_random_wilcoxon_p': float(wilcoxon(d_t, d_r).pvalue),
                'share_of_labse_optimum': float((d_t.mean() - d_r.mean()) / (d_l.mean() - d_r.mean())),
                'gold_top1_base': int(sum(r['base_rank'] == 1 for r in rows)),
                'gold_top1_after_tfidf': int(sum(r['rank_top_tfidf'] == 1 for r in rows)),
                'gold_top1_after_random_median': int(sum(r['rank_random_median'] == 1 for r in rows))}
        out['langs'][lang] = {'summary': summ, 'rows': rows}
        print(f"{lang}: n={summ['n']} Spearman(TF-IDF word attr, LaBSE occlusion) mean {summ['rho_mean']:.2f} "
              f"(>0 in {100*summ['rho_positive_share']:.0f}%)  drop in gold cosine: top-3 TF-IDF {summ['drop_top_tfidf_mean']:.4f}, "
              f"random {summ['drop_random_mean']:.4f}, top-3 LaBSE {summ['drop_top_labse_mean']:.4f} "
              f"(p={summ['tfidf_vs_random_wilcoxon_p']:.2g})  ({time.time()-t0:.0f}s)", flush=True)
    return out


if __name__ == '__main__':
    from anisomorphism import LANGS
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--langs', nargs='*', default=LANGS)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n-queries', type=int, default=50)
    ap.add_argument('-o', '--out', required=True)
    a = ap.parse_args()
    out = main(a.langs, a.seed, a.n_queries)
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    json.dump(out, open(a.out, 'w'), indent=1)
    print('wrote', a.out)
