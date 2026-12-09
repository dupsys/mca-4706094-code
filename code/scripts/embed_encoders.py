#!/usr/bin/env python3
"""Sentence embeddings from pretrained multilingual encoders (frozen, no fine-tuning).

  labse     sentence-transformers/LaBSE (768-d). Trained with a translation-
            ranking objective on web-mined parallel sentences, so its source
            and English spaces are already aligned before any mapping.
  afroxlmr  Davlan/afro-xlmr-large-76L (1024-d), XLM-R large adapted by masked
            language modelling to 76 African languages; no parallel objective.
            Sentence vector = attention-masked mean of the last hidden layer.

The encoders are used as fixed feature extractors: nothing is fitted on any
row of this corpus here, so the 80/20 split is applied downstream exactly as
for TF-IDF. Embeddings are cached to runs/encoders/<model>_<corpus>_<lang>_{src,en}.npy.

usage: embed_encoders.py --model labse afroxlmr [--corpus flores] [--langs ...]
"""
import argparse, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
sys.path.insert(0, HERE)
import numpy as np
import torch
from anisomorphism import LANGS
from run_xai_exact import load

ROOT = os.path.join(HERE, '..', '..')
OUT = os.path.join(ROOT, 'runs', 'encoders')
DEVICE = 'mps' if torch.backends.mps.is_available() else 'cpu'


def labse():
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer('sentence-transformers/LaBSE', device=DEVICE)
    return lambda s: m.encode(s, batch_size=64, convert_to_numpy=True, show_progress_bar=False)


def afroxlmr():
    from transformers import AutoTokenizer, AutoModel
    name = 'Davlan/afro-xlmr-large-76L'
    tok = AutoTokenizer.from_pretrained(name)
    mod = AutoModel.from_pretrained(name).to(DEVICE).eval()

    @torch.no_grad()
    def enc(sents, bs=32):
        out = []
        for i in range(0, len(sents), bs):
            b = tok(sents[i:i + bs], padding=True, truncation=True, max_length=256, return_tensors='pt').to(DEVICE)
            h = mod(**b).last_hidden_state
            m = b['attention_mask'].unsqueeze(-1).to(h.dtype)
            out.append(((h * m).sum(1) / m.sum(1)).float().cpu().numpy())
        return np.concatenate(out)
    return enc


MODELS = {'labse': labse, 'afroxlmr': afroxlmr}


def path(model, corpus, lang, side):
    return os.path.join(OUT, f'{model}_{corpus}_{lang}_{side}.npy')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', nargs='+', choices=list(MODELS), default=list(MODELS))
    ap.add_argument('--corpus', choices=['flores', 'adage'], default='flores')
    ap.add_argument('--langs', nargs='*', default=LANGS)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    for name in a.model:
        enc = MODELS[name]()
        for lang in a.langs:
            src, en = load(a.corpus, lang)
            for side, s in (('src', src), ('en', en)):
                f = path(name, a.corpus, lang, side)
                if os.path.exists(f):
                    continue
                t0 = time.time()
                E = enc(list(s))
                assert E.shape[0] == len(s) and np.all(np.isfinite(E))
                np.save(f, E.astype(np.float32))
                print(f'{name} {a.corpus}/{lang} {side} {E.shape} {time.time()-t0:.0f}s', flush=True)
