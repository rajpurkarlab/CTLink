"""Rule-based post-processing of CTLink probability maps.

All arrays are in VoxTell's inference grid: the CT reoriented to RAS canonical and transposed to (z, y, x)
(see ctlink.inference.to_inference_grid). Probability maps are uint8 (sigmoid x 255).

Rules (ReXGroundingCT finding categories: 1a-1f non-focal, 1c emphysema, 2a-2h focal, 2d nodules):
  1. threshold: `thr` for focal findings and emphysema, `thr_nonfocal` for the other non-focal findings
  2. lobe/side restriction: keep voxels within `dilate` voxels of the lobes named in the sentence
     (TotalSegmentator 'total' lobes: 10 LUL, 11 LLL, 12 RUL, 13 RML, 14 RLL)
  3. emphysema: keep voxels within `gate_dilate` voxels of 3x3x3-median-filtered attenuation below -`gate_hu` HU
  4. optional (`nodule_cap`, off in the paper's settings): nodules keep at most the N most probable voxels,
     N = that percentile of v2 reference nodule volumes
  5. drop connected components smaller than `rel_filter` x the largest component (the most probable one is kept)
  6. optional (`fill_empty`): if nothing of >= `min_size` voxels survives, add the most probable blob in the
     named region, capped at the `fill_empty` volume percentile of the category
  7. drop connected components smaller than `min_size` voxels (18-connectivity, as in the challenge evaluator)
"""
import json, os, re
import numpy as np
from scipy import ndimage

LOBE_IDS = {"LUL": 10, "LLL": 11, "RUL": 12, "RML": 13, "RLL": 14}
LEFT, RIGHT = {"LUL", "LLL"}, {"RUL", "RML", "RLL"}
NONFOCAL_THR = {"1a", "1b", "1d", "1e", "1f"}      # non-focal categories with the higher threshold (emphysema 1c excluded)
S26 = np.ones((3, 3, 3), bool)
S18 = ndimage.generate_binary_structure(3, 2)       # the challenge evaluator's connectivity
PRIORS = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "resources", "volume_priors.json")))

# settings used in the paper
PRESETS = {
    # single CTLink model (min_size 10 = the challenge evaluator's own minimum component size; chosen on the validation set).
    # The paper's single-model test-set results (Table 3) used min_size=50 (predict.py --min_size 50).
    "single": dict(thr=0.5, thr_nonfocal=0.9, dilate=32, gate_hu=910, gate_dilate=3, nodule_cap=0, rel_filter=0.05,
                   fill_empty=0, min_size=10),
    # CTLink ensemble (mean of seven models' probability maps)
    "ensemble": dict(thr=0.35, thr_nonfocal=0.8, dilate=32, gate_hu=910, gate_dilate=3, nodule_cap=0, rel_filter=0.05,
                     fill_empty=75, min_size=50),
    # threshold only
    "none": dict(thr=0.5, thr_nonfocal=0.5, dilate=-1, gate_hu=0, gate_dilate=0, nodule_cap=0, rel_filter=0.0,
                 fill_empty=0, min_size=0),
}


# ---------------------------------------------------------------- location parsing
def parse_location(text: str):
    """Set of lobe codes named in the sentence, or None when no side/lobe is stated.
    Handles left/right/bilateral/both lungs, upper/middle/lower lobe(s), lingula (LUL), apex (upper),
    basal/base (lower). Side words bind to lobe words; a bare side means the whole lung."""
    t = text.lower()
    bilateral = bool(re.search(r"\b(bilateral|both lungs|both lower lobes|both upper lobes|both lung)\b", t))
    left = bool(re.search(r"\bleft\b", t)); right = bool(re.search(r"\bright\b", t))
    if bilateral or (left and right):
        sides = {"L", "R"}
    elif left:
        sides = {"L"}
    elif right:
        sides = {"R"}
    else:
        sides = set()
    lobes = set()
    if re.search(r"\bupper lobe|\bupper lobes|\bapic|\bapex|\bapices|\blingul", t): lobes.add("U")
    if re.search(r"\bmiddle lobe", t): lobes.add("M")
    if re.search(r"\blower lobe|\blower lobes|\bbasal|\bbase[s]?\b|\bbasilar", t): lobes.add("L")
    if re.search(r"\blingul", t): sides.add("L")
    if not sides and not lobes:
        return None
    if not sides:
        sides = {"L", "R"}
    out = set()
    for s in sides:
        cand = LEFT if s == "L" else RIGHT
        if not lobes:
            out |= cand
        else:
            for c in cand:
                if ("U" in lobes and c[1] == "U") or ("M" in lobes and c[1] == "M") or ("L" in lobes and c[1] == "L"):
                    out.add(c)
            if s == "L" and "M" in lobes and not ("U" in lobes or "L" in lobes):
                out |= cand   # no left middle lobe: keep the whole left lung
    return out or None


def region_mask(ts_total, lobes, dilate_vox=12):
    m = np.isin(ts_total, [LOBE_IDS[c] for c in lobes])
    if dilate_vox > 0 and m.any():
        m = ndimage.binary_dilation(m, iterations=dilate_vox)
    return m


def restrict(pred, ts_total, text, dilate_vox=12):
    """Zero predicted voxels outside the named region; unchanged if no region is named or the region is empty."""
    lobes = parse_location(text)
    if lobes is None:
        return pred
    rm = region_mask(ts_total, lobes, dilate_vox)
    if not rm.any():
        return pred
    return pred * rm.astype(pred.dtype)


# ---------------------------------------------------------------- helpers
def _topn(m, prob, n):
    if m.sum() <= n:
        return m
    t = np.sort(prob[m > 0])[-n]
    return ((m > 0) & (prob >= t)).astype(np.uint8)


def _rel_filter(m, prob, rel):
    if not rel or not m.any():
        return m
    lbl, n = ndimage.label(m, structure=S26)
    if n <= 1:
        return m
    idx = np.arange(1, n + 1); sz = np.bincount(lbl.ravel())[1:]; mx = np.atleast_1d(ndimage.maximum(prob, lbl, idx))
    keep = sz >= rel * sz.max(); keep[int(np.argmax(mx))] = True
    return np.isin(lbl, idx[keep]).astype(m.dtype)


def _fill_blob(prob, ts, text, dil, cat, vox_ml, m0, pct, min_size):
    """Most probable blob: the component around the probability peak inside the named region, grown until it has
    >= min_size voxels, capped at the category's volume-prior percentile."""
    q = prob * restrict(np.ones(prob.shape, np.uint8), ts, text, dil) if dil >= 0 else prob
    if q.max() == 0:
        q = prob
    if q.max() == 0:
        return m0
    pk = np.unravel_index(int(np.argmax(q)), q.shape); comp = None
    for frac in (0.5, 0.35, 0.25, 0.15, 0.1, 0.05):
        lb, _ = ndimage.label(q >= max(frac * q.max(), 1), structure=S26); comp = lb == lb[pk]
        if comp.sum() >= min_size:
            break
    key = cat[:2] if cat[:2] in PRIORS else None
    if key:
        comp = _topn(comp.astype(np.uint8), q, max(int(PRIORS[key][f"vol_ml_p{pct}"] / vox_ml), min_size)).astype(bool)
    return (m0 > 0) | comp


def remove_small(m, min_size):
    if min_size <= 0 or not m.any():
        return m
    lbl, n = ndimage.label(m, structure=S18)
    sz = np.bincount(lbl.ravel()); small = np.where(sz < min_size)[0]; small = small[small > 0]
    if small.size:
        m = m * ~np.isin(lbl, small)
    return m.astype(np.uint8)


# ---------------------------------------------------------------- main entry
def postprocess(probs, sentences, categories, ts_total, ct=None, voxel_ml=1.0, preset="single", **overrides):
    """probs: (N, z, y, x) uint8; sentences / categories: N strings (category '' if unknown);
    ts_total: (z, y, x) TotalSegmentator 'total' labels in the same grid (None = no lobe restriction);
    ct: (z, y, x) HU in the same grid (needed for emphysema gating); voxel_ml: voxel volume in mL.
    Returns (N, z, y, x) uint8 binary masks."""
    p = dict(PRESETS[preset]); p.update(overrides)
    out = np.zeros(probs.shape, np.uint8); laa = None
    for i, (text, cat) in enumerate(zip(sentences, categories)):
        P = probs[i]
        t = p["thr_nonfocal"] if cat in NONFOCAL_THR else p["thr"]
        m = (P > round(t * 255)).astype(np.uint8)
        dil = p["dilate"] if ts_total is not None else -1
        if dil >= 0:
            m = restrict(m, ts_total, text, dil)
        if cat == "1c" and p["gate_hu"] and ct is not None and m.any():
            if laa is None:
                # low-attenuation map, computed once per scan inside the bounding box (+8 voxels) of the first gated
                # emphysema mask (as in the experiments reported in the paper)
                zz, yy, xx = np.where(m); bb = tuple(slice(max(a.min() - 8, 0), a.max() + 9) for a in (zz, yy, xx))
                cm = np.zeros(ct.shape, np.float32); cm[bb] = ndimage.median_filter(ct[bb].astype(np.float32), size=3)
                laa = cm < -p["gate_hu"]
                laa = ndimage.binary_dilation(laa, iterations=p["gate_dilate"]) if p["gate_dilate"] else laa
            m = m * laa.astype(np.uint8)
        if p["nodule_cap"] and cat == "2d" and m.any():
            n = max(int(PRIORS["2d"][f"vol_ml_p{p['nodule_cap']}"] / voxel_ml), 1)
            m = _topn(m, P, n)
        m = _rel_filter(m, P, p["rel_filter"])
        if p["fill_empty"]:
            lb, nb = ndimage.label(m, structure=S26)
            if nb == 0 or np.bincount(lb.ravel())[1:].max() < p["min_size"]:
                m = _fill_blob(P, ts_total, text, dil, cat, voxel_ml, m, p["fill_empty"], p["min_size"])
        out[i] = remove_small(m.astype(np.uint8), p["min_size"])
    return out
