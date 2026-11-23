"""Precompute the frozen Qwen3-Embedding-4B sentence embeddings for every finding sentence of the given sources,
with VoxTell's own embedding routine (identical to inference). Output: npz {lowercased sentence: float16[2560]}.

usage: python -m ctlink.embed_text OUT.npz --sources v1_train_corrected,v2_train,val [--device cuda]"""
import argparse, os
import numpy as np, torch
from ctlink.data import build_index


def embed_sentences(sentences, device="cuda", model_dir=None, batch=64, bank=None, log=print):
    """Add embeddings for `sentences` (lowercased) to `bank` (dict) and return it."""
    from voxtell.inference.predictor import VoxTellPredictor
    bank = {} if bank is None else bank
    todo = sorted({s.lower() for s in sentences} - set(bank))
    if not todo:
        return bank
    pred = VoxTellPredictor(model_dir=model_dir or os.environ["VOXTELL_MODEL"], device=torch.device(device),
                            use_precomputed_embeddings=False)
    for i in range(0, len(todo), batch):
        chunk = todo[i:i + batch]
        emb = pred.embed_text_prompts(chunk).squeeze(0).float().cpu().numpy().astype(np.float16)   # (n, 2560)
        bank.update(zip(chunk, emb))
        if (i // batch) % 10 == 0:
            log(f"embedded {i + len(chunk)}/{len(todo)}")
    del pred; torch.cuda.empty_cache()
    return bank


def save_bank(bank, path):
    np.savez(path + ".tmp.npz", **bank); os.replace(path + ".tmp.npz", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--sources", default="v1_train_corrected,v2_train,val")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    recs = build_index(a.sources.split(","), require_ct=False)
    sents = [t for r in recs for t in r["findings"].values()]
    bank = {}
    if os.path.exists(a.out):
        z = np.load(a.out); bank = {k: z[k] for k in z.files}
    bank = embed_sentences(sents, device=a.device, bank=bank)
    save_bank(bank, a.out)
    print(f"saved {len(bank)} embeddings to {a.out}")
