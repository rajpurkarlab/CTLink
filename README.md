# CTLink

**CTLink: A Text-Prompted Segmentation Model for Linking Radiology Report Findings to 3D Chest CT Scans**

Give CTLink a chest CT scan and a sentence from its report, such as *"Two nodules in the right lower lobe"*, and it
returns a 3D mask of that finding.

CTLink is fine-tuned from [VoxTell](https://huggingface.co/mrokuss/VoxTell) v1.1 ([code](https://github.com/MIC-DKFZ/VoxTell)) on
[ReXGroundingCT and ReXGroundingCTv2](https://huggingface.co/datasets/rajpurkarlab/ReXGroundingCT).
Weights: [huggingface.co/rajpurkarlab/CTLink](https://huggingface.co/rajpurkarlab/CTLink).

## Results

| | Instance F1 | Dice | Hit rate |
|---|:---:|:---:|:---:|
| **ReXGrounding challenge validation** | | | |
| VoxTell | 0.175 | 0.234 | 0.533 |
| CTLink | **0.456** | **0.400** | **0.816** |
| **ReXGrounding challenge test** | | | |
| Challenge winner | 0.341 | **0.375** | 0.768 |
| CTLink ensemble | **0.386** | 0.373 | **0.782** |

Hit rate: share of findings with Dice ≥ 0.1. All metrics from the official challenge evaluator.

## Install

```bash
git clone https://github.com/rajpurkarlab/CTLink.git
cd CTLink && pip install -e .
export VOXTELL_MODEL=/path/to/voxtell_v1.1        # VoxTell v1.1, from github.com/MIC-DKFZ/VoxTell
huggingface-cli download rajpurkarlab/CTLink --local-dir weights
```

## Usage

```bash
python -m ctlink.predict --checkpoints weights/ctlink.pth --ct scan.nii.gz \
    --sentence "Two nodules in the right lower lobe" \
    --sentence "Centrilobular emphysema in both upper lobes" \
    --out findings.nii.gz
```

The output is a 4D NIfTI with one mask per sentence, on the grid of the input scan.
Add `--ts_total` (a [TotalSegmentator](https://github.com/wasserth/TotalSegmentator) `total` mask) to restrict each
finding to the lobes its sentence names. Replace `--checkpoints ...` with `--ensemble weights/ensemble` to run the
seven-model ensemble.

The single model removes predicted components smaller than 10 voxels by default (the setting chosen on the validation
set). The single-model CTLink results on the test set in the paper (Table 3) were produced with `--min_size 50`.

## Training

```bash
export CTLINK_DATA=/path/to/data          # layout: configs/sources.json
bash scripts/train_ctlink.sh              # validation model
bash scripts/train_ctlink_final.sh        # test-set model (validation scans added)
bash scripts/train_ensemble_members.sh    # the other six ensemble members
```

## Citation

```bibtex
@article{baharoon2026ctlink,
  title={CTLink: A Text-Prompted Segmentation Model for Linking Radiology Report Findings to 3D Chest CT Scans},
  author={Baharoon, Mohammed and Kim, Sung Eun and Alabbad, Mahmoud Hussain and Bijnens, Lucas and Piracha, Ali and Alwasiah, Reem and Yahyan, Talal and Alamoudi, Abdulrahman and Alshehri, Mashael and Alsager, Rayan and others},
  journal={arXiv preprint arXiv:2611.31222},
  year={2026}
}
```

## License

Code: Apache-2.0. Model weights and ReXGroundingCT: CC BY-NC-SA 4.0.
