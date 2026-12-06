#!/usr/bin/env bash
# Fingerprint, plan (residual-encoder M planner) and preprocess the three datasets.
# Requires nnU-Net v2 and the nnUNet_raw, nnUNet_preprocessed and nnUNet_results environment variables.
set -euo pipefail
nnUNetv2_plan_and_preprocess -d 7 8 9 -pl nnUNetPlannerResEncM -c 3d_fullres --verify_dataset_integrity
