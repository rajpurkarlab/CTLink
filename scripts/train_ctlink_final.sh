#!/bin/bash
# CTLink as evaluated on the challenge test set: the same recipe with the 200 validation scans added to training
# (sampled as often as v2 scans), batch size 4 on one GPU, final checkpoint used.
set -e
python -m ctlink.train --run_name ctlink_final \
  --sources v1_train_corrected,v2_train,val --source_weights v1_train_corrected=1,v2_train=3,val=3 \
  --embeddings "$CTLINK_DATA/cache/text_embeddings.npz" \
  --patch 192,256,256 --epochs 300 --iters_per_epoch 250 --batch_size 4 --lr 1e-5 "$@"
