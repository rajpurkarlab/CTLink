"""Scoring with the official ReXGroundingCT challenge evaluator (rexrank_eval_fast.py, distributed with the
dataset on Hugging Face: https://huggingface.co/datasets/rajpurkarlab/ReXGroundingCT). Set $CTLINK_EVAL to its path.

Reference masks are written in the same inference grid as the predictions (see ctlink.inference)."""
import json, os, subprocess, sys
import numpy as np, nibabel as nib
from ctlink.data import load_case


def evaluator_path():
    p = os.environ.get("CTLINK_EVAL", "")
    if not os.path.exists(p):
        raise RuntimeError("set $CTLINK_EVAL to rexrank_eval_fast.py from the ReXGroundingCT dataset")
    return p


def write_gt(records, gt_dir):
    """Reference masks (instance labels kept) in the inference grid, plus the evaluator's dataset file."""
    os.makedirs(gt_dir, exist_ok=True)
    for r in records:
        out = f"{gt_dir}/{r['name']}"
        if os.path.exists(out):
            continue
        img, seg, bbox = load_case(r)
        nib.save(nib.Nifti1Image(seg, np.eye(4)), out + ".tmp.nii.gz"); os.replace(out + ".tmp.nii.gz", out)
    json.dump({"test": [{"seg_path": r["name"]} for r in records]}, open(f"{gt_dir}/eval_dataset.json", "w"))


def score_dir(gt_dir, pred_dir, num_workers=4, global_only=False, min_size=None):
    """Run the evaluator on a folder of predictions; returns its summary dict (hit_rate, mean_global_dice_per_case,
    overall_instance_f1, ...). global_only skips the (slow) instance matching."""
    out_json = f"{pred_dir}/results.json"
    if os.path.exists(out_json):
        os.remove(out_json)
    cmd = [sys.executable, "-I", evaluator_path(), "--gt_dir", gt_dir, "--pred_dir", pred_dir, "--output_json", out_json,
           "--dataset_json", f"{gt_dir}/eval_dataset.json", "--num_workers", str(num_workers)]
    if global_only:
        cmd.append("--global_only")
    if min_size is not None:
        cmd += ["--min_size", str(min_size)]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    return json.load(open(out_json))["summary"]
