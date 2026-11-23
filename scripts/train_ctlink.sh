#!/bin/bash
# CTLink as evaluated on the validation set: VoxTell v1.1 fine-tuned on the corrected v1 masks + v2 scans
# (v2 sampled 3x), 192x256x256 crops, 75,000 iterations at an effective batch size of 4 (2 GPUs x 2), lr 1e-5.
# Requires: $VOXTELL_MODEL (VoxTell v1.1 folder), $CTLINK_DATA (data root, see configs/sources.json).
set -e
torchrun --nproc_per_node=2 -m ctlink.train --run_name ctlink_val \
  --sources v1_train_corrected,v2_train --source_weights v1_train_corrected=1,v2_train=3 \
  --embeddings "$CTLINK_DATA/cache/text_embeddings.npz" \
  --patch 192,256,256 --epochs 300 --iters_per_epoch 250 --batch_size 2 --lr 1e-5 "$@"
