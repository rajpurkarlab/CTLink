"""Run CTLink (one checkpoint) or the CTLink ensemble (several checkpoints) and post-process the predictions.

Single scan:
  python -m ctlink.predict --ct scan.nii.gz --ts_total scan_ts_total.nii.gz \
      --sentence "Two nodules in the right lower lobe" --category 2d \
      --sentence "Centrilobular emphysema in both upper lobes" --category 1c \
      --checkpoints ctlink.pth --out pred.nii.gz
  Output: 4D NIfTI (x, y, z, finding) on the CT's grid. Categories are optional (they enable the category rules).

Dataset (scores with the official evaluator when --score is given):
  python -m ctlink.predict --source val --checkpoints ctlink.pth --out_dir runs/val_single --score
  python -m ctlink.predict --source val --ensemble weights/ensemble --out_dir runs/val_ensemble --score
"""
import argparse, json, os, sys
import numpy as np, nibabel as nib, torch
from ctlink.data import build_index, load_config, load_embeddings
from ctlink.model import load_ctlink
from ctlink.inference import make_predictor, predict_probs, to_inference_grid, to_native_space, voxel_ml
from ctlink.postprocess import postprocess


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoints", nargs="+", default=[])
    ap.add_argument("--ensemble", default="", help="folder with ensemble.json and member checkpoints (the paper's CTLink ensemble)")
    ap.add_argument("--patch", default="", help="override the z,y,x input patch stored in the checkpoints")
    ap.add_argument("--preset", default=None, choices=["single", "ensemble", "none"],
                    help="post-processing settings (default: single for one checkpoint, ensemble for several)")
    ap.add_argument("--min_size", type=int, default=None, help="override the preset's minimum component size (voxels)")
    ap.add_argument("--tile_step", type=float, default=0.5)
    ap.add_argument("--device", default="cuda")
    # single scan
    ap.add_argument("--ct"); ap.add_argument("--ts_total", help="TotalSegmentator 'total' mask of the CT (lobe restriction)")
    ap.add_argument("--sentence", action="append", default=[]); ap.add_argument("--category", action="append", default=[])
    ap.add_argument("--out")
    ap.add_argument("--save_probs", action="store_true", help="also write the mean probability maps (uint8)")
    # dataset
    ap.add_argument("--source"); ap.add_argument("--out_dir"); ap.add_argument("--embeddings", default="")
    ap.add_argument("--score", action="store_true"); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    patch = tuple(int(v) for v in a.patch.split(",")) if a.patch else None
    if a.ensemble:
        spec = json.load(open(os.path.join(a.ensemble, "ensemble.json")))
        a.checkpoints = [os.path.normpath(os.path.join(a.ensemble, m)) for m in spec["members"]]
    assert a.checkpoints, "give --checkpoints or --ensemble"
    preset = a.preset or ("single" if len(a.checkpoints) == 1 else "ensemble")
    over = {"min_size": a.min_size} if a.min_size is not None else {}
    pred = make_predictor(device=a.device, tile_step=a.tile_step)
    pred.network = None; torch.cuda.empty_cache()
    models = [load_ctlink(c, patch=patch, device=a.device) for c in a.checkpoints]

    if a.ct:
        assert a.sentence and a.out, "--ct needs --sentence (one or more) and --out"
        cats = a.category if a.category else [""] * len(a.sentence)
        assert len(cats) == len(a.sentence), "give one --category per --sentence (or none)"
        probs = predict_probs(pred, models, a.ct, a.sentence)
        ts = to_inference_grid(a.ts_total) if a.ts_total else None
        ct = to_inference_grid(a.ct, np.float32)
        masks = postprocess(probs, a.sentence, cats, ts, ct=ct, voxel_ml=voxel_ml(a.ct), preset=preset, **over)
        nib.save(to_native_space(masks, a.ct), a.out)
        if a.save_probs:
            nib.save(to_native_space(probs, a.ct), a.out.replace(".nii", "_probs.nii"))
        print(f"wrote {a.out} ({len(a.sentence)} findings, preset {preset})")
        return

    assert a.source and a.out_dir, "dataset mode needs --source and --out_dir"
    cfg = load_config()
    recs = build_index([a.source], config=cfg)[: a.limit or None]
    emb = load_embeddings(a.embeddings) if a.embeddings else None
    os.makedirs(a.out_dir, exist_ok=True)
    for i, r in enumerate(recs):
        out = f"{a.out_dir}/{r['name']}"
        if os.path.exists(out):
            continue
        keys = sorted(r["findings"]); sents = [r["findings"][k] for k in keys]
        cats = [r["categories"].get(str(k), "") for k in keys]
        probs = predict_probs(pred, models, r["ct"], sents, embeddings=emb)
        ts = to_inference_grid(os.path.join(cfg["ts_dir"], r["name"]))
        ct = to_inference_grid(r["ct"], np.float32)
        masks = postprocess(probs, sents, cats, ts, ct=ct, voxel_ml=voxel_ml(r["ct"]), preset=preset, **over)
        nib.save(nib.Nifti1Image(masks, np.eye(4)), out + ".tmp.nii.gz"); os.replace(out + ".tmp.nii.gz", out)
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{len(recs)}", flush=True)
    if a.score:
        from ctlink.evaluate import write_gt, score_dir
        gt = f"{a.out_dir}_gt"; write_gt(recs, gt)
        s = score_dir(gt, a.out_dir)
        json.dump(s, open(f"{a.out_dir}/summary.json", "w"), indent=1)
        print({k: round(s[k], 4) for k in ["hit_rate", "mean_global_dice_per_case", "overall_instance_f1"] if k in s})


if __name__ == "__main__":
    main()
