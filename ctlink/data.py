"""Dataset index, case loading and the training crop dataset.

Images are loaded exactly as VoxTell inference loads them (nnU-Net NibabelIOWithReorient: RAS canonical,
(z, y, x) axis order, crop_to_nonzero, per-image z-score). Masks get the same reorientation and crop.
"""
import json, os, random, re
import numpy as np, nibabel as nib, torch
from torch.utils.data import Dataset
from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient
from nnunetv2.preprocessing.cropping.cropping import crop_to_nonzero
from nnunetv2.preprocessing.normalization.default_normalization_schemes import ZScoreNormalization
from acvl_utils.cropping_and_padding.bounding_boxes import crop_to_bbox

DEFAULT_CONFIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "sources.json")
PARTIAL_CAP = 3          # ReXGroundingCT v1 training masks annotate at most three instances per finding
NONFOCAL = {"1a", "1b", "1c", "1d", "1e", "1f"}


def load_config(path=None):
    """Read configs/sources.json (or `path`), expanding ${VAR} with environment variables."""
    raw = open(path or os.environ.get("CTLINK_SOURCES", DEFAULT_CONFIG)).read()
    raw = re.sub(r"\$\{(\w+)\}", lambda m: os.environ.get(m.group(1), m.group(0)), raw)
    cfg = json.loads(raw)
    unresolved = re.findall(r"\$\{\w+\}", json.dumps(cfg))
    if unresolved:
        raise RuntimeError(f"unset environment variables in the sources config: {sorted(set(unresolved))}")
    return cfg


def build_index(sources, config=None, require_ct=True):
    """Records {name, ct, seg, findings {idx: sentence}, entity_counts, categories, source, partial} for the
    named sources of the config."""
    cfg = config or load_config()
    recs = []
    for src in sources:
        s = cfg["sources"][src]
        for x in json.load(open(s["json"]))[s["split"]]:
            ct = os.path.join(cfg["ct_dir"], x["name"])
            dirs = s["seg_dir"] if isinstance(s["seg_dir"], list) else [s["seg_dir"]]     # several folders: first one that has the mask
            seg = next((p for p in (os.path.join(d, x["name"]) for d in dirs) if os.path.exists(p)), os.path.join(dirs[0], x["name"]))
            if require_ct and not (os.path.exists(ct) and os.path.exists(seg)):
                continue
            if not x["findings"]:
                continue
            recs.append({"name": x["name"], "ct": ct, "seg": seg, "source": src,
                         "findings": {int(k): v for k, v in x["findings"].items()},
                         "entity_counts": {int(k): v for k, v in x.get("entity_counts", {}).items()},
                         "categories": {str(k): v for k, v in x.get("categories", {}).items()},
                         "partial": bool(s["partial"])})
    return recs


def load_case(rec):
    """CT and 4D mask in VoxTell's inference space: (img (1,z,y,x) float32 z-scored, seg (F,z,y,x) uint8, bbox)."""
    img, _ = NibabelIOWithReorient().read_images([rec["ct"]])
    img = img.astype(np.float32)
    img, _, bbox = crop_to_nonzero(img, None)
    img = ZScoreNormalization(intensityproperties={}).run(img, None)
    aff = nib.load(rec["ct"]).affine
    seg4d = np.asanyarray(nib.load(rec["seg"]).dataobj)
    chans = []
    for i in range(seg4d.shape[0]):
        can = nib.as_closest_canonical(nib.Nifti1Image(seg4d[i].astype(np.uint8), aff))
        chans.append(np.asanyarray(can.dataobj).transpose(2, 1, 0))
    seg = np.stack(chans).astype(np.uint8)
    seg = crop_to_bbox(seg, [[0, seg.shape[0]]] + bbox)
    assert seg.shape[1:] == img.shape[1:], (rec["name"], seg.shape, img.shape)
    return img, seg, bbox


def is_nonfocal(category):
    return category in NONFOCAL


class CropDataset(Dataset):
    """Each item: one random finding of one scan -> one 3D crop, its binary target and a voxel loss weight.

    Partial labels: for findings of partially annotated sources (v1) that reach the three-instance cap,
    background voxels get weight `neg_weight_partial`, because unlabeled instances of the finding may exist.
    `category_weights` (e.g. {"1": 3.0}) makes findings of a main category more likely to be drawn within a scan."""

    def __init__(self, records, embeddings, patch=(192, 192, 192), p_fg=0.5, neg_weight_partial=0.3, seed=0,
                 category_weights=None):
        self.recs = records; self.emb = embeddings; self.patch = tuple(patch)
        self.p_fg = p_fg; self.neg_weight_partial = neg_weight_partial
        self.category_weights = category_weights or {}
        self.rng = random.Random(seed)

    def __len__(self):
        return len(self.recs)

    def _crop(self, arr, lo):
        """arr[..., lo:lo+patch] with zero padding where the crop leaves the volume."""
        shape = arr.shape[-3:]; out = np.zeros(arr.shape[:-3] + self.patch, dtype=arr.dtype)
        src = []; dst = []
        for d in range(3):
            s0 = max(lo[d], 0); s1 = min(lo[d] + self.patch[d], shape[d])
            src.append(slice(s0, s1)); dst.append(slice(s0 - lo[d], s1 - lo[d]))
        out[(..., *dst)] = arr[(..., *src)]
        return out

    def __getitem__(self, i):
        rec = self.recs[i]
        img, seg, _ = load_case(rec)
        fs = sorted(rec["findings"])
        if self.category_weights:
            cats = rec.get("categories", {})
            ws = [self.category_weights.get(str(cats.get(str(f_), ""))[:1], 1.0) for f_ in fs]
            f = self.rng.choices(fs, weights=ws, k=1)[0]
        else:
            f = self.rng.choice(fs)
        target = seg[f] > 0
        shape = img.shape[1:]
        if target.any() and self.rng.random() < self.p_fg:          # foreground-centred crop (with jitter)
            idx = np.flatnonzero(target.ravel()); v = np.unravel_index(self.rng.choice(idx.tolist()), shape)
            lo = [int(v[d]) - self.patch[d] // 2 + self.rng.randint(-self.patch[d] // 4, self.patch[d] // 4) for d in range(3)]
            lo = [min(max(lo[d], 0), max(shape[d] - self.patch[d], 0)) for d in range(3)]
        else:
            lo = [self.rng.randint(0, max(shape[d] - self.patch[d], 0)) for d in range(3)]
        x = self._crop(img, lo).astype(np.float32, copy=False)
        y = self._crop(target[None].astype(np.uint8), lo)
        w = np.ones(self.patch, dtype=np.float32)
        if rec["partial"] and rec["entity_counts"].get(f, 0) >= PARTIAL_CAP:
            w[y[0] == 0] = self.neg_weight_partial
        e = torch.from_numpy(self.emb[rec["findings"][f].lower()].astype(np.float32))
        return {"image": torch.from_numpy(x), "target": torch.from_numpy(y).float(),
                "weight": torch.from_numpy(w), "text": e, "name": rec["name"], "finding": f}


def load_embeddings(path):
    """Cached sentence embeddings (npz {lowercased sentence: float16[2560]}), see ctlink/embed_text.py."""
    z = np.load(path)
    return {k.lower(): z[k] for k in z.files}
