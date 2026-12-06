# Reproducing the article

Every number in the tables and figures is computed by the modules below from the model predictions
and the curated lesion instance maps. The published outputs are in [`results/`](../results/).

## What can be rerun from this repository alone

All modules, and the complete pipeline, run on the synthetic study of the test suite
(`python -m unittest discover -s tests -t .`). The table, FCD comparison, age-group and controls
comparison steps also run on the released per-case results of the open-dataset patients and
controls (`results/internal/per_case_open_datasets`, `results/comparison/per_case_open_datasets`,
`results/controls/per_control_open_datasets`) and on the tables in `data/`, for example

```bash
python -m cortseer.tables --label open --results results/internal/per_case_open_datasets --lesions data/lesions.csv --out outputs/open
python -m cortseer.controls_comparison --cortseer results/controls/per_control_open_datasets --meld data/meld_controls.csv --controls data/controls.csv --out outputs/open_controls
```

These runs give results for the open-dataset subset (252 patients, 270 controls), not the published
numbers, which also include the institutional cohort (48 patients, 19 controls) and the external
test set (76 patients). The institutional cases enter the published files in aggregate only, for
example as the Institutional rows of `results/controls/controls_specificity_by_source.csv`. The
Table 1 columns for the open-dataset cases can be computed from `data/` with
`cortseer.characteristics`.

Rerunning the published numbers in full needs the predictions and instance maps of all cases.
Images, masks and predictions are not distributed; see the data availability section of the README.
The external FCD comparison and the external age groups also need the external per-patient table
(age, lesion types), which is not distributed; its eligibility flow is given in
`comparison/external_fcd_eligibility.csv`.

## Map from article to code

| Article | Module | Output (in `results/`) |
| --- | --- | --- |
| Table 1, participant, imaging and lesion characteristics | `cortseer.characteristics` | `characteristics/table1_internal_controls.csv`, `characteristics/table1_external.csv` |
| Table 2, internal cohort: sensitivity, PPV, false positives, Dice | `cortseer.detection`, `cortseer.tables` | `internal/summary.csv`, `internal/internal_main_table.csv`, `internal/internal_noFP_ci.csv` |
| Table 2, specificity in controls | `cortseer.controls` | `controls/control_specificity.csv` |
| Table 3, external test set | `cortseer.detection`, `cortseer.tables` | `external/summary.csv`, `external/external_main_table.csv`, `external/external_noFP_ci.csv` |
| Table 4, comparison with MELD Graph, FCD patients: patient-level sensitivity | `cortseer.detection` (MELD Graph scoring), `cortseer.fcd_comparison` | `comparison/internal_fcd_*.csv`, `comparison/external_fcd_*.csv`, `comparison/meld_internal_summary.csv` |
| Table 4, per-lesion sensitivity, cluster PPV and Dice with their tests (post hoc) | `cortseer.meld_secondary` | `comparison/internal_meld_lesion_ppv_dice.csv`, `comparison/external_meld_lesion_ppv_dice.csv` |
| Table 4, specificity of both methods in the same 172 controls | `cortseer.controls_comparison` | `controls/controls_head_to_head*.csv`, `controls/controls_specificity_paired_summary.csv`, `controls/controls_paired_tests.csv` |
| Figure 5, detection performance of CortSeer and MELD Graph | `cortseer.figure` | `figure/figure_data.csv`, `figure/Figure_performance.png` |
| Results, pediatric performance and children younger than 4 years | `cortseer.age_groups` | `age_groups/internal_*.csv`, `age_groups/external_*.csv` |
| Table S2 (Section S5), paired comparisons between configurations | `cortseer.tables` | `internal/internal_paired_tests.csv`, `external/external_paired_tests.csv` |
| Table S3 and Figure S1 (Section S6), minimum predicted-cluster volume, including no filter | `cortseer.sweep` | `sweep/cluster_size_sweep.csv`, `sweep/cluster_size_sweep.png` |
| Section S6, effect of the 0.10 mL filter (exact McNemar) | `cortseer.sweep` | `sweep/threshold_effect_mcnemar.csv` |
| Table S4 (Section S7), lesion sensitivity by etiology, volume and lobe | `cortseer.tables` | `internal/internal_lesion_subgroups.csv`, `internal/internal_rare_lesions.csv` |
| Table S5 and Figure S2 (Section S8), lesion-level sensitivity by diagnosis and model | `cortseer.diagnosis` | `diagnosis/internal_diagnosis_sensitivity.csv`, `diagnosis/external_diagnosis_sensitivity.csv`, `diagnosis/Figure_diagnosis.png` |
| Table S6 (Section S9), patients eligible for the MELD Graph comparison | `cortseer.fcd_comparison` | `comparison/internal_fcd_eligibility.csv`, `comparison/external_fcd_eligibility.csv` |
| Table S7 (Section S9), MELD Graph specificity by source, including LEMON | `cortseer.controls_comparison` | `controls/controls_specificity_by_source.csv`, `controls/controls_meld_separate_datasets.csv` |
| Table S8 (Section S10), processing time per participant | `cortseer.processing_time`, `cortseer.time_difference` | `processing_time/summary.csv`, `processing_time/meld_post_reconstruction_per_batch.csv` |
| Table S9 (Section S10), paired differences in processing time | `cortseer.time_difference` | `processing_time/time_difference_paired.csv` |
| Figure S3 (Section S11), Dice by configuration, Wilcoxon tests with Holm correction | `cortseer.dice` | `dice/dice_by_configuration.csv`, `dice/dice_paired_tests.csv`, `dice/Figure_dice.png` |
| Section S12, volume of missed and detected lesions (Mann-Whitney U test) | `cortseer.missed_volume` | `missed_volume/internal_missed_volume.csv` |
| Results without a minimum cluster size | `cortseer.detection`, `cortseer.controls` | `unfiltered/` |

Table S1 (report-screening terms for MR-RATE, Section S3) and Sections S1 to S4 (eligibility,
reader workflow, case identification and annotation provenance) describe how cases and masks were
obtained, and Figures S4 and S5 (Section S12) show images of missed lesions and false-positive
clusters; these are not computed by this code. The 20 mm border-zone columns (`*_border`) of the
evaluation outputs are not used in the article.

## Full rerun

[`scripts/reproduce_paper.sh`](../scripts/reproduce_paper.sh) runs every step in order. Its inputs
are environment variables:

| Variable | Content |
| --- | --- |
| `INTERNAL_MAPS`, `EXTERNAL_MAPS` | instance maps, `<case>.nii.gz` |
| `NNUNET_RESULTS` | folder containing `Dataset007_v2_FLAIR_only`, `Dataset008_v3_T1_only` and `Dataset009_v3_FLAIR_T1`, each with `nnUNetTrainer__nnUNetResEncUNetMPlans__3d_fullres/fold_*/validation/` |
| `EXTERNAL_PREDICTIONS` | folder with `FLAIR_only/`, `T1_only/`, `FLAIR_T1/` |
| `CONTROL_PREDICTIONS` | folder with `FLAIR_only/`, `T1_only/`, `FLAIR_T1/` |
| `MELD_INTERNAL`, `MELD_EXTERNAL` | folders with `T1/` and `T1FLAIR/` MELD Graph predictions (see `cortseer.meld_inputs`) |
| `PATIENTS`, `LESIONS`, `CONTROLS`, `MELD_CONTROLS` | per-case tables with the columns of `data/` |
| `EXTERNAL_PATIENTS`, `EXTERNAL_LESIONS` | the same for the external test set |
| `OUT` | new, empty output folder |

The order of the configurations on the command line sets the bootstrap seeds (see
[methods](methods.md)); the script uses the order of the article: T2-FLAIR, T1, T1+T2-FLAIR. Inside
the evaluation outputs the configurations keep their model keys (`FLAIR-only`, `T1-only`,
`T1+FLAIR`); the derived tables use the article names.

The processing-time analysis reads the files written by the pipelines (FreeSurfer
`recon-all.done`, MELD Graph report PDFs, nnU-Net output modification times) and is run separately.
In the article, CortSeer ran on one RTX 5090 and MELD Graph on the central processing unit of the
same workstation, with up to six FreeSurfer reconstructions in parallel. Of the 172 head-to-head
controls, 171 have a CortSeer time per configuration (the first case of each run includes model
loading and is not timed), 171 have a MELD Graph T1 time (the reconstruction of one control did not
record a finished `recon-all.done`) and 75 a MELD Graph T1+T2-FLAIR time, so the paired differences
use 170 and 74 controls.

```bash
python -m cortseer.processing_time --fs-timing FS_TIMING --meld-predictions MELD_PREDICTIONS --cortseer T2-FLAIR FLAIR_DIR --cortseer T1 T1_DIR --cortseer T1+T2-FLAIR T1FLAIR_DIR --control-ref FLAIR_DIR --exclude-source LEMON --host HOST --out-dir OUT
```

```bash
python -m cortseer.time_difference OUT
```

## Checks against the published results

The modules were checked against the outputs from which the article was written. The evaluation
of a subset of development patients reproduced the per-case and per-cluster files; rescoring all
289 controls reproduced the specificity of every configuration; rescoring the external test set
reproduced every file of the primary and of the unfiltered external evaluation; and the table, FCD
comparison, controls comparison, sweep, figure, Table 1 and age-group steps, rerun on the full
inputs, reproduced every file in `results/`. The external FCD rows were recomputed from the
per-case files of the 32 eligible patients. The controls comparison and the figure include one MELD
Graph T1 run of a Bonn control that was completed on another computer after the first analysis
(one cluster, so a false positive), which brings the head-to-head set from 171 to 172 controls.
The external FCD comparison resamples patients in the order of the contributing institution's
pseudonym keys (`--case-order`), as in the article.

`processing_time/summary.csv` was written by an earlier version of `cortseer.processing_time` with
the same algorithm, in which the inputs were labelled `T1-only` and `T1+FLAIR`; the published file
uses the article names and is otherwise unchanged. `time_difference_paired.csv` and
`meld_post_reconstruction_per_batch.csv` were computed by the current `cortseer.time_difference`
from the run and batch files of that analysis, with the same labels.

Key values:

| Quantity | Value |
| --- | --- |
| Internal, T2-FLAIR, all patients | 90.3% (271/300) [87.0, 93.3] |
| Internal, common cohort: T2-FLAIR / T1 / T1+T2-FLAIR / union | 258 / 227 / 251 / 271 of 287 |
| Internal, T2-FLAIR vs T1+T2-FLAIR, common cohort | P = .19 |
| Controls, specificity: T2-FLAIR / T1 / T1+T2-FLAIR / union | 258 / 273 / 259 / 235 of 289 |
| External, T2-FLAIR, all patients | 73.7% (56/76) [63.2, 82.9] |
| External, patients with 3D T1: T2-FLAIR / T1 / T1+T2-FLAIR / union | 51 / 44 / 53 / 57 of 70 |
| FCD, internal (126): CortSeer T2-FLAIR / T1 / T1+T2-FLAIR / union; MELD Graph T1 / T1+T2-FLAIR | 108 / 99 / 105 / 117; 82 / 82 |
| FCD, internal, same input: T1 99 vs 82; T1+T2-FLAIR 105 vs 82 | P = .005; P < .001 |
| FCD, external (32): CortSeer T2-FLAIR / T1 / T1+T2-FLAIR / union; MELD Graph T1 / T1+T2-FLAIR | 24 / 21 / 25 / 27; 18 / 18 |
| FCD, external, same input: T1 21 vs 18; T1+T2-FLAIR 25 vs 18 | P = .45; P = .02 |
| Head to head, specificity: CortSeer T2-FLAIR / T1 / T1+T2-FLAIR / union; MELD Graph T1 / T1+T2-FLAIR | 155 / 162 / 156 / 146; 103 / 73 of 172 |
| MELD Graph specificity in LEMON (reported apart): T1 / T1+T2-FLAIR | 32/59 / 18/46 |
| Age groups, internal, T2-FLAIR: definitely pediatric / possibly pediatric / adult | 64/71 / 84/96 / 187/204 |
| Age groups, external, T2-FLAIR: pediatric / adult | 20/28 / 36/48 |
| Age groups, FCD, internal adult, same input: T1 56 vs 46; T1+T2-FLAIR 63 vs 48 | P = .04; P = .003 |
| Younger than 4 years (2 internal, 9 external): T2-FLAIR / union | 9/11 / 10/10 |
| Processing time, median per case: CortSeer T2-FLAIR / T1 / T1+T2-FLAIR | 16 / 16 / 22 s (171 controls) |
| Processing time, median per run: MELD Graph T1 / T1+T2-FLAIR (FreeSurfer alone) | 2.5 h (2.4 h, 171 runs) / 2.6 h (2.5 h, 75 runs) |
| MELD Graph post-reconstruction time, median per batch (31 batches) | 0.6 h |
