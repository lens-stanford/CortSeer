# Per-case tables and result files

## Scope

`data/` lists every curated case from the open datasets: 252 development patients with 268 lesions
(Bonn, IDEAS, MR-RATE, UCSF-PDGM) and 270 lesion-free controls (Bonn, IDEAS, LEMON), with the
outcome of every method in each control. The 48 institutional patients, 19 institutional controls
and 76 external patients are not listed, because their images cannot be shared under institutional
ethics and privacy restrictions; they enter the published results in aggregate only. Images and lesion masks are not distributed; images
are available from the source datasets under their own terms of use.

| Dataset | Content | Acquisition period (as given by the source) | Source |
| --- | --- | --- | --- |
| Bonn | presurgical MRI of people with epilepsy and focal cortical dysplasia type II, with healthy controls | patients identified 2006 to 2021; not stated for controls | Schuch et al., Sci Data 2023, https://doi.org/10.1038/s41597-023-02386-7 |
| IDEAS | Imaging Database for Epilepsy And Surgery, people who had epilepsy surgery, with healthy controls | surgery January 2003 to June 2022; scan dates not shared | Taylor et al., Epilepsia 2025, https://doi.org/10.1111/epi.18192 |
| MR-RATE | brain and spine MRI volumes with paired radiology reports, Istanbul Medipol University | not stated | https://huggingface.co/datasets/Forithmus/MR-RATE |
| UCSF-PDGM | University of California San Francisco preoperative diffuse glioma MRI | 2015 to 2021 | Calabrese et al., The Cancer Imaging Archive, https://doi.org/10.7937/TCIA.BDGF-8V37 |
| LEMON | MPI-Leipzig Mind-Brain-Body dataset of healthy volunteers | September 2013 to September 2015 | Babayan et al., OpenNeuro, https://doi.org/10.18112/OPENNEURO.DS000221.V1.0.0 |

Case identifiers combine the dataset name and the identifier used in this study. They are
pseudonymous keys; the tables hold no names, dates of birth, scan dates or other direct
identifiers. Missing values are empty cells.

## `data/participants.csv`

One row per participant included from a public dataset (252 patients and 270 controls).

| Column | Content |
| --- | --- |
| `case` | identifier used in this study and in all other tables |
| `dataset` | source dataset: `Bonn`, `IDEAS`, `LEMON`, `MR-RATE` or `UCSF-PDGM` |
| `role` | `patient` (development cohort) or `control` (lesion-free control) |
| `source_id` | identifier of the participant or examination in the source dataset |
| `source_id_type` | field of the source dataset that holds `source_id`: `participant_id` (Bonn and LEMON, BIDS subject label), `ID` (IDEAS metadata release), `study_uid` (MR-RATE examination) or `subject ID` (UCSF-PDGM) |

## `data/patients.csv`

One row per development patient from an open dataset (252).

| Column | Content |
| --- | --- |
| `case` | case identifier |
| `dataset` | source dataset: `Bonn`, `IDEAS`, `MR-RATE` or `UCSF-PDGM` |
| `sex` | `F` or `M` |
| `age_at_scan` | age in years at the examination: exact years (MR-RATE, UCSF-PDGM) or a 5-year bin such as `16-20` (Bonn, IDEAS) |
| `age_low`, `age_high` | bounds of the age bin in years (equal for exact ages) |
| `age_midpoint` | bin midpoint in years, used for the median age |
| `pediatric_definite` | 1 when the patient was certainly 21 years or younger (bin entirely at or below 21 years) |
| `pediatric_possible` | 1 when the patient may have been 21 years or younger (bin starting at or below 21 years; includes the definitely pediatric patients) |
| `field_strength_t` | magnetic field strength in tesla |
| `vendor` | scanner vendor: `Siemens`, `Philips` or `GE` (GE HealthCare) |
| `t1_3d_available` | 1 when a 3D T1-weighted acquisition was available (common cohort) |
| `n_lesions` | number of curated lesions in the instance map |
| `reference_standard` | `Histopathology` (surgical specimen available) or `Radiological only` |
| `specimen_available` | 1 when a surgical specimen was examined |
| `histopathology_diagnostic` | 1 when the specimen gave a histopathologic diagnosis |
| `all_lesions_fcd` | 1 when every lesion of the patient is focal cortical dysplasia |
| `cv_fold_t2flair`, `cv_fold_t1`, `cv_fold_t1flair` | cross-validation fold (0 to 4) of the T2-FLAIR, T1 and T1+T2-FLAIR models; empty when the model did not use the patient (no 3D T1) |

## `data/lesions.csv`

One row per curated lesion of these patients (268).

| Column | Content |
| --- | --- |
| `case` | patient identifier, as in `patients.csv` |
| `lesion_id` | integer label of the lesion in the instance map |
| `lesion_key` | `<case>__L<lesion_id>` |
| `dataset` | source dataset |
| `lesion_group` | etiology group used in the tables: `FCD`, `Tumor`, `Indeterminate`, `Gliosis`, `Encephalocele` or `Meningioangiomatosis` |
| `lesion_subgroup` | finer diagnosis: `FCD`, `Glioma`, `Glioneuronal / low-grade tumor`, `Indeterminate on imaging`, `Unspecified subtle lesion`, `Gliosis / non-neoplastic`, `Encephalocele` or `Meningioangiomatosis` |
| `pathology_detail` | histopathologic diagnosis in ILAE (FCD) or WHO 2021 (tumor) terms, where available; empty otherwise |
| `diagnosis_basis` | `Histopathology` or `Radiological only` |
| `hemisphere` | predominant hemisphere, `L` or `R` |
| `lobe` | predominant lobe: `frontal`, `temporal`, `parietal`, `occipital`, `insula` or `cingulate` |
| `volume_ml` | lesion volume in mL, from the instance map |

## `data/controls.csv`

One row per lesion-free control from an open dataset (270).

| Column | Content |
| --- | --- |
| `case` | control identifier |
| `dataset` | source dataset: `Bonn`, `IDEAS` or `LEMON` |
| `control_type` | `Healthy volunteer` for all open-dataset controls (the 19 institutional controls are clinical examinations with normal MRI) |
| `sex` | `F` or `M` |
| `age_at_scan` | age category as reported by the source: 5-year bins, or the IDEAS open-ended categories `>55` and `<20`; empty for two LEMON controls without an age |
| `age_low`, `age_high` | bounds of the category in years; the open bound of an open-ended category is empty |
| `age_midpoint` | value used for the median age: the bin midpoint, 57 years for `>55` (11 controls) and 17 years for `<20` (2 controls) |
| `pediatric_definite`, `pediatric_possible` | as in `patients.csv`; empty when the age is unknown |
| `field_strength_t` | magnetic field strength in tesla |
| `vendor` | scanner vendor |
| `t1_3d_available` | 1 when a 3D T1-weighted acquisition was available |

Ages are missing for two LEMON controls, so control age statistics in the article use 287 of the
289 controls.

## `data/meld_controls.csv`

One row per MELD Graph run in an open-dataset control (411 runs in 214 controls). This table is an
input of `cortseer.controls_comparison`.

| Column | Content |
| --- | --- |
| `case` | control identifier, as in `controls.csv` |
| `dataset` | source dataset |
| `arm` | MELD Graph input: `T1` or `T1+T2-FLAIR` |
| `meld_fp` | 1 when MELD Graph reported any cluster (false positive), 0 otherwise |

All 153 Bonn and IDEAS controls have runs of both inputs. MELD Graph produced output in 59 of the
117 LEMON controls with T1 input and in 46 with T1+T2-FLAIR input; LEMON controls without output have
no row.

## `data/control_results.csv`

One row per open-dataset control (270) with the outcome of every method. It is the
`per_control_outcomes.csv` output of `cortseer.controls_comparison` run on
`results/controls/per_control_open_datasets`, `data/meld_controls.csv` and `data/controls.csv`, and
the test suite checks that it is reproduced from those files.

| Column | Content |
| --- | --- |
| `case` | control identifier, as in `controls.csv` |
| `dataset` | source dataset |
| `cortseer_t2flair_specific`, `cortseer_t1_specific`, `cortseer_t1t2flair_specific`, `cortseer_union_specific` | 1 when no CortSeer cluster of at least 0.10 mL remained with T2-FLAIR, T1, T1+T2-FLAIR or the union of the three (control counted as specific), 0 otherwise |
| `meld_t1_specific`, `meld_t1t2flair_specific` | 1 when MELD Graph with T1 or T1+T2-FLAIR input reported no cluster, 0 when it reported one; empty when there is no MELD Graph output for that input |
| `meld_analysis` | `head to head` for the controls of the MELD Graph specificity comparison (output for both inputs, LEMON excluded; 153 open-dataset controls of the 172), `reported apart` for LEMON controls with any MELD Graph output (61), empty otherwise |

Together with the Institutional rows of `results/controls/controls_specificity_by_source.csv`, these
rows give the specificity of every method in all 289 controls and in the 172 head-to-head controls.

## Result files

Per-case results are released for the open-dataset cases in the `per_case_open_datasets` and
`per_control_open_datasets` folders of `results/`; the remaining files hold the aggregate results of
the full cohorts. `<model>` is `FLAIR-only` (T2-FLAIR), `T1-only` (T1), `T1_FLAIR` (T1+T2-FLAIR),
`Union`, `MELD_T1` or `MELD_T1FLAIR` (MELD Graph with T1 or T1+T2-FLAIR input). These keys also
appear in the `model` column of `summary.csv` and `control_specificity.csv` (where `T1+FLAIR` stands
for T1+T2-FLAIR) and in the per-lesion column names; all derived tables use the article names. In
the aggregate result files the institutional cohort is labelled `Institutional`. Columns ending in
`_overlap` use the primary criterion (at least one shared voxel); columns ending in `_border` use the
20 mm border-zone criterion, which the article does not use.

### `per_case_<model>.csv`

One row per patient scored by the model.

| Column | Content |
| --- | --- |
| `case` | patient identifier |
| `n_lesions` | lesions in the instance map |
| `n_clusters` | predicted clusters after merging and, for CortSeer in the primary analysis, the 0.10 mL filter |
| `predicted_voxels`, `lesion_voxels`, `overlapping_voxels` | voxel counts of the whole binarized prediction (before the size filter), of the reference and of their intersection |
| `dice`, `jaccard` | Dice and Jaccard indices of the whole binarized prediction and reference |
| `detected_overlap` | 1 when at least one cluster detects at least one lesion |
| `lesions_detected_overlap` | lesions detected by at least one cluster |
| `true_positive_clusters_overlap`, `false_positive_clusters_overlap` | clusters that detect at least one lesion, and clusters that detect none |
| `detected_border`, `lesions_detected_border`, `true_positive_clusters_border`, `false_positive_clusters_border` | the same under the border-zone criterion |

### `per_cluster_<model>.csv`

One row per predicted cluster.

| Column | Content |
| --- | --- |
| `case` | patient identifier |
| `cluster` | cluster number within the patient |
| `voxels`, `volume_cm3` | cluster size in voxels and in mL (cm³) |
| `detects_lesion_overlap`, `detects_lesion_border` | 1 when the cluster detects a lesion under each criterion |
| `lesions_overlapped` | labels of the lesions the cluster shares voxels with, separated by vertical bars |

### `per_lesion.csv`

One row per lesion: `case`, `lesion_id`, `lesion_voxels`, `lesion_volume_cm3`, then
`<model>_detected_overlap` and `<model>_detected_border` for each model of the run (empty when the
model did not score the patient), and `hemisphere` and `lobe` from the lesion table.

### `summary.csv`

One row per model of an evaluation run.

| Column | Content |
| --- | --- |
| `model` | model key |
| `cases`, `lesions` | patients and lesions scored |
| `patients_detected`, `sensitivity_patient`, `sensitivity_patient_ci_low`, `sensitivity_patient_ci_high` | detected patients, patient sensitivity and its bootstrap interval (fractions) |
| `lesions_detected`, `sensitivity_lesion`, `sensitivity_lesion_ci_low`, `sensitivity_lesion_ci_high` | the same per lesion |
| `predicted_clusters`, `true_positive_clusters`, `ppv_cluster`, `ppv_cluster_ci_low`, `ppv_cluster_ci_high` | pooled cluster counts and positive predictive value with its bootstrap interval |
| `false_positive_clusters`, `false_positives_per_case_median`, `false_positives_per_case_mean`, `cases_without_false_positive` | false-positive clusters in total, per patient, and patients without any |
| `dice_detected_median` | median Dice of the detected patients |
| `patients_detected_border`, `lesions_detected_border` | detected patients and lesions under the border-zone criterion |

### Controls

| File | Columns |
| --- | --- |
| `per_control_<model>.csv` | `case`; `n_clusters`, clusters remaining after the size filter; `total_predicted_ml` and `largest_cluster_ml`, volume of the prediction before the filter and of its largest cluster; `clean`, 1 when no cluster remained |
| `per_control_cluster_<model>.csv` | `case`, `cluster` and `volume_ml` of every remaining cluster, largest first |
| `control_specificity.csv` | `model`, `controls`, `controls_clean`, `specificity` with Wilson interval (`specificity_ci_low`, `specificity_ci_high`, fractions), `false_positive_clusters`, `false_positives_per_control` |
| `controls_specificity_by_source.csv` | `method`, `source` (dataset, `All controls` for CortSeer, `Comparison set` for MELD Graph), `n`, `specific`, `pct`, `ci_low`, `ci_high` (Wilson, percent) and `text` |
| `controls_head_to_head.csv`, `controls_specificity_paired_summary.csv`, `controls_meld_separate_datasets.csv` | specificity of each method in the stated set of controls, in the same columns; `by_source` gives the MELD Graph counts per dataset |
| `controls_head_to_head_tests.csv`, `controls_paired_tests.csv` | `comparison`, `n`, specific controls per method, discordant counts, exact McNemar P value (`p_exact_mcnemar`, `p_text`) |

### Derived tables

The derived tables (`*_main_table.csv`, `*_fcd_comparator.csv`, `*_paired_tests.csv`,
`*_age_groups_*.csv`, `cluster_size_sweep.csv`, `threshold_effect_mcnemar.csv`, the processing-time
files and `figure_data.csv`) are labelled with the article names and give counts, percentages,
intervals and P values in the form printed in the article; their columns are described in the
docstring of the module that writes them (`python -m cortseer.<module> --help`).

`run_manifest.json`, written by every evaluation run, records the configuration, library versions,
cases scored and output checksums; it is not released because it lists local paths.
