"""Build the VoxTell v1.1 network exactly as the VoxTell predictor does (CTLink uses the same architecture)."""
import os, pydoc
import numpy as np, torch
from batchgenerators.utilities.file_and_folder_operations import load_json, join
from voxtell.model.voxtell_model import VoxTellModel


def build_voxtell(model_dir=None, deep_supervision=True, load_weights=True, patch=None):
    """Return (network, patch_size). `model_dir` = the VoxTell v1.1 folder (plans.json, fold_0/), default $VOXTELL_MODEL.
    With `load_weights` the published VoxTell weights are loaded (the starting point of CTLink training).

    patch: optional (z, y, x) input size. VoxTell's bottleneck positional encoding is a fixed sinusoidal
    PositionalEncoding3D buffer sized for 192^3 inputs, so it is recomputed for other patch sizes
    (CTLink is trained and run on 192 x 256 x 256 crops)."""
    model_dir = model_dir or os.environ["VOXTELL_MODEL"]
    plans = load_json(join(model_dir, "plans.json"))
    cfg = plans["configurations"]["3d_fullres"]
    arch_kwargs = dict(**cfg["architecture"]["arch_kwargs"])
    for k in cfg["architecture"]["_kw_requires_import"]:
        if arch_kwargs[k] is not None:
            arch_kwargs[k] = pydoc.locate(arch_kwargs[k])
    net = VoxTellModel(input_channels=1, **arch_kwargs, decoder_layer=4, text_embedding_dim=2560,
                       num_maskformer_stages=5, num_heads=32, query_dim=2048,
                       project_to_decoder_hidden_dim=2048, deep_supervision=deep_supervision)
    if load_weights:
        ck = torch.load(join(model_dir, "fold_0", "checkpoint_final.pth"), map_location="cpu", weights_only=False)
        missing, unexpected = net.load_state_dict(ck["network_weights"], strict=False)
        assert not unexpected, unexpected
        if missing:
            print("WARNING missing keys:", missing[:10])
    patch_size = list(cfg["patch_size"])
    if patch is not None and list(patch) != patch_size:
        from einops import rearrange
        from positional_encodings.torch_encodings import PositionalEncoding3D
        stride = int(np.prod([s[0] for s in arch_kwargs["strides"][: 4 + 1]]))   # total downsampling at decoder_layer=4
        h, w, d = [int(p // stride) for p in patch]
        pe = PositionalEncoding3D(net.pos_embed.shape[-1])(torch.zeros(1, h, w, d, net.pos_embed.shape[-1]))
        net.pos_embed = rearrange(pe, "b h w d c -> (h w d) b c").to(net.pos_embed.dtype)
        patch_size = list(patch)
    return net, patch_size


def load_ctlink(checkpoint, patch=None, model_dir=None, device="cuda"):
    """A trained CTLink network for inference (deep supervision off). Returns (network, patch).
    The input patch is read from the checkpoint (released checkpoints store it); `patch` overrides it."""
    sd = torch.load(checkpoint, map_location="cpu", weights_only=False)
    patch = tuple(patch or sd.get("patch") or sd.get("args", {}).get("patch") or (192, 192, 192))
    if isinstance(patch[0], str) or isinstance(patch, str):
        patch = tuple(int(v) for v in "".join(patch).split(","))
    net, _ = build_voxtell(model_dir=model_dir, deep_supervision=False, load_weights=False, patch=patch)
    net.load_state_dict(sd["network_weights"] if "network_weights" in sd else sd)
    return net.to(device).eval(), patch
