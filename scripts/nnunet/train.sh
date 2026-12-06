#!/usr/bin/env bash
# Five-fold cross-validation with the default trainer (1000 epochs) for one dataset.
#   bash train.sh 7     T2-FLAIR
#   bash train.sh 8     T1
#   bash train.sh 9     T1+FLAIR (channel 0 T2-FLAIR, channel 1 T1)
# Out-of-fold predictions are written to fold_<k>/validation and are the input of cortseer.detection.
set -euo pipefail
dataset=${1:?dataset id: 7, 8 or 9}
for fold in 0 1 2 3 4; do
  nnUNetv2_train "$dataset" 3d_fullres "$fold" -p nnUNetResEncUNetMPlans
done
