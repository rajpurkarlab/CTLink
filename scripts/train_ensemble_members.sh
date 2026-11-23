#!/bin/bash
# The six other members of the CTLink ensemble (the first member is scripts/train_ctlink_final.sh, seed 0).
# All use the data of the test-set model: corrected v1 masks + v2 scans + the 200 validation scans.
set -e
COMMON="--sources v1_train_corrected,v2_train,val --embeddings $CTLINK_DATA/cache/text_embeddings.npz --patch 192,256,256 --iters_per_epoch 250"

# four more trainings of the CTLink recipe with different random seeds
for s in 1 2 3 4; do
  python -m ctlink.train --run_name ctlink_seed$s $COMMON --source_weights v1_train_corrected=1,v2_train=3,val=3 \
    --epochs 300 --batch_size 4 --lr 1e-5 --seed $s
done

# non-focal findings sampled three times as often (50 000 iterations at batch size 2)
python -m ctlink.train --run_name ctlink_nonfocal3x $COMMON --source_weights v1_train_corrected=1,v2_train=3,val=3 \
  --epochs 200 --batch_size 2 --lr 1e-5 --category_weights 1=3

# fine-tuned for 10 000 iterations without the non-focal findings of v1 scans, starting from a 50 000-iteration
# training at batch size 2
python -m ctlink.train --run_name ctlink_b2 $COMMON --source_weights v1_train_corrected=1,v2_train=3,val=3 \
  --epochs 200 --batch_size 2 --lr 1e-5
python -m ctlink.train --run_name ctlink_nonfocal_ft $COMMON --source_weights v1_train_corrected=1,v2_train=5,val=5 \
  --epochs 40 --batch_size 2 --lr 3e-6 --warmup_iters 200 --init_from runs/ctlink_b2/checkpoint_latest.pth \
  --drop_nonfocal_sources v1_train_corrected
