#!/usr/bin/env bash
# Recomputes every table and figure of the article from the model predictions.
#
# Inputs are given as environment variables (see docs/reproduce.md for the expected layout):
#   INTERNAL_MAPS        curated lesion instance maps, development cohort
#   EXTERNAL_MAPS        curated lesion instance maps, external test set
#   NNUNET_RESULTS       folder with the three nnU-Net results folders (out-of-fold predictions)
#   EXTERNAL_PREDICTIONS folder with FLAIR_only, T1_only and FLAIR_T1 prediction folders
#   CONTROL_PREDICTIONS  folder with FLAIR_only, T1_only and FLAIR_T1 control prediction folders
#   MELD_INTERNAL        folder with T1 and T1FLAIR MELD Graph predictions (<case>.nii.gz)
#   MELD_EXTERNAL        as MELD_INTERNAL, external test set
#   PATIENTS, LESIONS    per-case tables of the development cohort (data/ has the open-dataset part)
#   EXTERNAL_PATIENTS, EXTERNAL_LESIONS   per-case tables of the external test set
#   CONTROLS, MELD_CONTROLS               per-control tables (data/controls.csv, data/meld_controls.csv)
#   EXTERNAL_CASE_ORDER  optional: CSV with a case column, resampling order of the external FCD comparison
#   OUT                  new, empty output folder
#   PYTHON               interpreter with cortseer installed (default: python)
#
# Model keys used in file names: FLAIR-only = T2-FLAIR, T1-only = T1, T1+FLAIR = T1+T2-FLAIR.
# The derived tables and figures use the article names.
set -euo pipefail
PYTHON=${PYTHON:-python}

for name in INTERNAL_MAPS EXTERNAL_MAPS NNUNET_RESULTS EXTERNAL_PREDICTIONS CONTROL_PREDICTIONS MELD_INTERNAL \
            MELD_EXTERNAL PATIENTS LESIONS EXTERNAL_PATIENTS EXTERNAL_LESIONS CONTROLS MELD_CONTROLS OUT; do
  if [ -z "${!name:-}" ]; then echo "set $name (see docs/reproduce.md)"; exit 1; fi
done
if [ -e "$OUT" ] && [ -n "$(ls -A "$OUT")" ]; then echo "$OUT is not empty"; exit 1; fi
mkdir -p "$OUT"

PLANS=nnUNetTrainer__nnUNetResEncUNetMPlans__3d_fullres
INTERNAL_MODELS=(
  --predictions "FLAIR-only=$NNUNET_RESULTS/Dataset007_v2_FLAIR_only/$PLANS"
  --predictions "T1-only=$NNUNET_RESULTS/Dataset008_v3_T1_only/$PLANS"
  --predictions "T1+FLAIR=$NNUNET_RESULTS/Dataset009_v3_FLAIR_T1/$PLANS"
)
EXTERNAL_MODELS=(
  --flat-predictions "FLAIR-only=$EXTERNAL_PREDICTIONS/FLAIR_only"
  --flat-predictions "T1-only=$EXTERNAL_PREDICTIONS/T1_only"
  --flat-predictions "T1+FLAIR=$EXTERNAL_PREDICTIONS/FLAIR_T1"
)
CONTROL_MODELS=(
  --controls "FLAIR-only=$CONTROL_PREDICTIONS/FLAIR_only"
  --controls "T1-only=$CONTROL_PREDICTIONS/T1_only"
  --controls "T1+FLAIR=$CONTROL_PREDICTIONS/FLAIR_T1"
)

"$PYTHON" -m cortseer.detection --self-test

# Primary analysis: 0.10 mL minimum cluster volume.
"$PYTHON" -m cortseer.detection --instance-dir "$INTERNAL_MAPS" --lesion-metadata "$LESIONS" \
  "${INTERNAL_MODELS[@]}" --min-cluster-ml 0.10 --out "$OUT/primary/internal"
"$PYTHON" -m cortseer.detection --instance-dir "$EXTERNAL_MAPS" --lesion-metadata "$EXTERNAL_LESIONS" \
  "${EXTERNAL_MODELS[@]}" --min-cluster-ml 0.10 --out "$OUT/primary/external"
"$PYTHON" -m cortseer.controls "${CONTROL_MODELS[@]}" --min-cluster-ml 0.10 --out "$OUT/primary/controls"

# Supplementary analysis: no minimum cluster size.
"$PYTHON" -m cortseer.detection --instance-dir "$INTERNAL_MAPS" --lesion-metadata "$LESIONS" \
  "${INTERNAL_MODELS[@]}" --out "$OUT/unfiltered/internal"
"$PYTHON" -m cortseer.detection --instance-dir "$EXTERNAL_MAPS" --lesion-metadata "$EXTERNAL_LESIONS" \
  "${EXTERNAL_MODELS[@]}" --out "$OUT/unfiltered/external"
"$PYTHON" -m cortseer.controls "${CONTROL_MODELS[@]}" --out "$OUT/unfiltered/controls"

# MELD Graph, scored on the same instance maps with its own thresholds.
"$PYTHON" -m cortseer.detection --instance-dir "$INTERNAL_MAPS" --lesion-metadata "$LESIONS" \
  --flat-predictions "MELD_T1=$MELD_INTERNAL/T1" --flat-predictions "MELD_T1FLAIR=$MELD_INTERNAL/T1FLAIR" \
  --out "$OUT/meld/internal"
"$PYTHON" -m cortseer.detection --instance-dir "$EXTERNAL_MAPS" --lesion-metadata "$EXTERNAL_LESIONS" \
  --flat-predictions "MELD_T1=$MELD_EXTERNAL/T1" --flat-predictions "MELD_T1FLAIR=$MELD_EXTERNAL/T1FLAIR" \
  --out "$OUT/meld/external"

# Tables 1 to 4, supplementary tables and figures.
"$PYTHON" -m cortseer.characteristics --patients "$PATIENTS" --lesions "$LESIONS" --controls "$CONTROLS" \
  --out "$OUT/table1.csv"
"$PYTHON" -m cortseer.tables --label internal --results "$OUT/primary/internal" --lesions "$LESIONS" --out "$OUT/tables"
"$PYTHON" -m cortseer.tables --label external --results "$OUT/primary/external" --out "$OUT/tables"
"$PYTHON" -m cortseer.fcd_comparison --label internal --cortseer "$OUT/primary/internal" --meld "$OUT/meld/internal" \
  --patients "$PATIENTS" --lesions "$LESIONS" --out "$OUT/tables"
"$PYTHON" -m cortseer.fcd_comparison --label external --cortseer "$OUT/primary/external" --meld "$OUT/meld/external" \
  --patients "$EXTERNAL_PATIENTS" --lesions "$EXTERNAL_LESIONS" ${EXTERNAL_CASE_ORDER:+--case-order "$EXTERNAL_CASE_ORDER"} \
  --out "$OUT/tables"
for label in internal external; do
  if [ "$label" = internal ]; then patients=$PATIENTS; else patients=$EXTERNAL_PATIENTS; fi
  "$PYTHON" -m cortseer.age_groups --label "$label" --cortseer "$OUT/primary/$label" --meld "$OUT/meld/$label" \
    --patients "$patients" --fcd-cases "$OUT/tables/${label}_fcd_cases.csv" --out "$OUT/age_groups"
done
"$PYTHON" -m cortseer.controls_comparison --cortseer "$OUT/primary/controls" --meld "$MELD_CONTROLS" \
  --controls "$CONTROLS" --out "$OUT/controls_comparison"
"$PYTHON" -m cortseer.sweep --results "$OUT/unfiltered/internal" --controls "$OUT/unfiltered/controls" \
  --primary-results "$OUT/primary/internal" --primary-controls "$OUT/primary/controls" --out "$OUT/sweep"
"$PYTHON" -m cortseer.figure data --tables "$OUT/tables" --controls "$OUT/primary/controls" \
  --controls-comparison "$OUT/controls_comparison" --out "$OUT/figure_data.csv"
"$PYTHON" -m cortseer.figure plot "$OUT/figure_data.csv" --out "$OUT/Figure_performance"

"$PYTHON" -m cortseer.characteristics --patients "$EXTERNAL_PATIENTS" --lesions "$EXTERNAL_LESIONS" \
  --out "$OUT/table1_external.csv"

# Table 4, per-lesion sensitivity, positive predictive value and Dice (post hoc).
for label in internal external; do
  "$PYTHON" -m cortseer.meld_secondary --label "$label" --cortseer "$OUT/primary/$label" --meld "$OUT/meld/$label" \
    --fcd-cases "$OUT/tables/${label}_fcd_cases.csv" --out "$OUT/tables"
done

# Table S5 and Figure S2, lesion-level sensitivity by diagnosis and model.
"$PYTHON" -m cortseer.diagnosis table --label internal --cortseer "$OUT/primary/internal" --meld "$OUT/meld/internal" \
  --lesions "$LESIONS" --fcd-cases "$OUT/tables/internal_fcd_cases.csv" --out "$OUT/diagnosis"
"$PYTHON" -m cortseer.diagnosis table --label external --cortseer "$OUT/primary/external" --meld "$OUT/meld/external" \
  --lesions "$EXTERNAL_LESIONS" --fcd-cases "$OUT/tables/external_fcd_cases.csv" --out "$OUT/diagnosis"
"$PYTHON" -m cortseer.diagnosis plot "$OUT/diagnosis/internal_diagnosis_sensitivity.csv" \
  "$OUT/diagnosis/external_diagnosis_sensitivity.csv" --out "$OUT/diagnosis/Figure_diagnosis"

# Figure S3, Dice by configuration; Section S12, volume of missed and detected lesions.
"$PYTHON" -m cortseer.dice --results internal="$OUT/primary/internal" --results external="$OUT/primary/external" \
  --out "$OUT/dice"
"$PYTHON" -m cortseer.missed_volume --results "$OUT/primary/internal" --model FLAIR-only --model T1+FLAIR \
  --model T1-only --out "$OUT/missed_volume/internal_missed_volume.csv"

echo "All outputs in $OUT"
