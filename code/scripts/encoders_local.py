"""Local encoders without sentence-transformers (Revision V2).

LaBSE as in sentence-transformers/LaBSE: transformer -> CLS token -> Dense(768, 768, tanh)
-> L2 normalisation (modules.json of the checkpoint). AfroXLMR-large-76L as in
embed_encoders.afroxlmr: attention-masked mean of the last hidden layer.
check_against_cache() verifies that these reproduce the cached embeddings of
embed_encoders.py.
"""
import glob, os
import numpy as np
import torch

DEVICE = 'cpu'


def labse():
    from transformers import AutoTokenizer, AutoModel
    from safetensors.torch import load_file
    name = 'sentence-transformers/LaBSE'
    tok = AutoTokenizer.from_pretrained(name)
    mod = AutoModel.from_pretrained(name).to(DEVICE).eval()
    snap = glob.glob(os.path.expanduser('~/.cache/huggingface/hub/models--sentence-transformers--LaBSE/snapshots/*/2_Dense'))[0]
    w = load_file(os.path.join(snap, 'model.safetensors'))
    dense = torch.nn.Linear(768, 768)
    dense.weight.data = w['linear.weight']; dense.bias.data = w['linear.bias']

    @torch.no_grad()
    def enc(sents, bs=64):
        out = []
        for i in range(0, len(sents), bs):
            b = tok(sents[i:i + bs], padding=True, truncation=True, max_length=256, return_tensors='pt')
            h = mod(**b).last_hidden_state[:, 0]
            e = torch.tanh(dense(h))
            out.append(torch.nn.functional.normalize(e, dim=1).numpy())
        return np.concatenate(out)
    return enc


def afroxlmr():
    from transformers import AutoTokenizer, AutoModel
    name = 'Davlan/afro-xlmr-large-76L'
    tok = AutoTokenizer.from_pretrained(name)
    mod = AutoModel.from_pretrained(name).to(DEVICE).eval()

    @torch.no_grad()
    def enc(sents, bs=32):
        out = []
        for i in range(0, len(sents), bs):
            b = tok(sents[i:i + bs], padding=True, truncation=True, max_length=256, return_tensors='pt')
            h = mod(**b).last_hidden_state
            m = b['attention_mask'].unsqueeze(-1).to(h.dtype)
            out.append(((h * m).sum(1) / m.sum(1)).float().numpy())
        return np.concatenate(out)
    return enc


MODELS = {'labse': labse, 'afroxlmr': afroxlmr}
