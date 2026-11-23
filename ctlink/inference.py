"""CTLink inference: sliding-window probability maps for one or several models (ensemble mean), then
rule-based post-processing.

Grids: predictions are computed in VoxTell's inference grid (CT reoriented to RAS canonical, axes (z, y, x)).
`to_native_space` maps masks back onto the voxel grid and orientation of the input NIfTI.
"""
import numpy as np, nibabel as nib, torch
from acvl_utils.cropping_and_padding.bounding_boxes import insert_crop_into_image
from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient


def make_predictor(device="cuda", model_dir=None, tile_step=0.5):
    """VoxTell's predictor, used for its preprocessing, sliding window and text embedding."""
    import os
    from voxtell.inference.predictor import VoxTellPredictor
    pred = VoxTellPredictor(model_dir=model_dir or os.environ["VOXTELL_MODEL"], device=torch.device(device),
                            use_precomputed_embeddings=False)
    pred.tile_step_size = tile_step
    return pred


def to_inference_grid(nifti_path, dtype=None):
    """Array of a NIfTI on the same grid as the predictions: RAS canonical, transposed to (z, y, x)."""
    img = nib.as_closest_canonical(nib.load(nifti_path))
    arr = np.asanyarray(img.dataobj)
    if dtype is not None:
        arr = arr.astype(dtype)
    return arr.transpose(2, 1, 0) if arr.ndim == 3 else arr.transpose(0, 3, 2, 1)


def to_native_space(masks, ct_path):
    """(N, z, y, x) masks in the inference grid -> NIfTI image on the CT's own grid and orientation, 4D (x, y, z, N)."""
    ct = nib.load(ct_path)
    can = nib.as_closest_canonical(ct)
    arr = np.asarray(masks).transpose(3, 2, 1, 0)                       # (x, y, z, N) in canonical orientation
    ornt = nib.orientations.ornt_transform(nib.orientations.io_orientation(can.affine),
                                           nib.orientations.io_orientation(ct.affine))
    arr = nib.orientations.apply_orientation(arr, ornt)
    return nib.Nifti1Image(arr.astype(np.uint8), ct.affine)


@torch.no_grad()
def predict_probs(predictor, models, ct_path, sentences, embeddings=None):
    """Mean probability map over `models` for each sentence: (N, z, y, x) uint8 (sigmoid x 255).

    models: list of (network, patch) pairs. Each model's map is quantized to uint8 before averaging, as in the
    paper's ensemble. embeddings: optional cache {lowercased sentence: vector}; otherwise the sentences are embedded here."""
    img, _ = NibabelIOWithReorient().read_images([ct_path])
    if embeddings is not None:
        e = torch.from_numpy(np.stack([embeddings[s.lower()].astype(np.float32) for s in sentences]))[None].to(predictor.device)
    else:
        e = predictor.embed_text_prompts(list(sentences))
    data, bbox, orig_shape = predictor.preprocess(img)
    acc = None
    for net, patch in models:
        predictor.network = net; predictor.patch_size = list(patch)
        pr = torch.sigmoid(predictor.predict_sliding_window_return_logits(data, e).float())
        q = (pr * 255).round().to(torch.uint8).cpu().numpy().astype(np.uint16); del pr
        acc = q if acc is None else acc + q
    mean = np.round(acc.astype(np.float32) / len(models)).astype(np.uint8)
    full = np.zeros([mean.shape[0], *orig_shape], dtype=np.uint8)
    return insert_crop_into_image(full, mean, bbox)


def voxel_ml(ct_path):
    return float(np.prod(nib.load(ct_path).header.get_zooms()[:3])) / 1000
