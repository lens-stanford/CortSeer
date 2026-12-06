#!/usr/bin/env bash
# Inference on new cases with the ensemble of the five fold models and test-time mirroring
# (nnU-Net defaults). Input files follow the nnU-Net naming: <case>_0000.nii.gz (T2-FLAIR or T1)
# and, for dataset 9, <case>_0001.nii.gz (T1) on the same grid as channel 0.
#   bash predict.sh 7 INPUT_FOLDER OUTPUT_FOLDER
set -euo pipefail
dataset=${1:?dataset id: 7, 8 or 9}
input=${2:?input folder}
output=${3:?output folder}
nnUNetv2_predict -i "$input" -o "$output" -d "$dataset" -c 3d_fullres -p nnUNetResEncUNetMPlans
