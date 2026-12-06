# Model training and inference

CortSeer consists of three nnU-Net v2 models trained with default settings. No hyperparameter,
preprocessing step, patch size or augmentation was changed.

| Dataset | Configuration | Input channels | Patients |
| --- | --- | --- | --- |
| `Dataset007_v2_FLAIR_only` | T2-FLAIR | 0: T2-FLAIR | 300 |
| `Dataset008_v3_T1_only` | T1 | 0: T1 | 287 |
| `Dataset009_v3_FLAIR_T1` | T1+T2-FLAIR | 0: T2-FLAIR, 1: T1 | 287 |

Common settings: residual-encoder U-Net, medium preset (planner `nnUNetPlannerResEncM`, plans
`nnUNetResEncUNetMPlans`), `3d_fullres` configuration, default trainer `nnUNetTrainer` (1000 epochs),
five-fold cross-validation, test-time mirroring at inference. Labels: 0 background, 1 lesion.
Training used PyTorch 2.11 with CUDA 12.8 on a single NVIDIA RTX 5090.

The `dataset.json` and `plans.json` of each model are in [`configs/nnunet/`](../configs/nnunet/).
The plans record the target spacing, patch size, network topology, normalization and resampling
that nnU-Net derived from the training data; with the same training data, `nnUNetv2_plan_and_preprocess`
reproduces them.

## Commands

The scripts in [`scripts/nnunet/`](../scripts/nnunet/) contain the commands used. They expect the
nnU-Net environment variables `nnUNet_raw`, `nnUNet_preprocessed` and `nnUNet_results`.

```bash
bash scripts/nnunet/plan_and_preprocess.sh
bash scripts/nnunet/train.sh 7
bash scripts/nnunet/train.sh 8
bash scripts/nnunet/train.sh 9
```

Each training run writes its out-of-fold predictions to
`nnUNet_results/<dataset>/nnUNetTrainer__nnUNetResEncUNetMPlans__3d_fullres/fold_<k>/validation/`.
These are the predictions scored for the development cohort (`--predictions` in
`cortseer.detection`).

New cases (external test set, controls) are predicted with `nnUNetv2_predict` defaults, which
ensemble the five fold models (`checkpoint_final.pth`) with test-time mirroring:

```bash
bash scripts/nnunet/predict.sh 7 INPUT_FOLDER OUTPUT_FOLDER
```

For the two-channel model the T1 image must have the same shape, affine and header zooms as the
T2-FLAIR image (to about 1e-6); otherwise nnU-Net stops with "Background workers died".

## Fold assignment

`data/patients.csv` lists the cross-validation fold of every open-dataset patient for each model
(`cv_fold_t2flair`, `cv_fold_t1`, `cv_fold_t1flair`), read from the location of its out-of-fold
prediction.

## Model weights

Trained model weights are not included in this repository.
