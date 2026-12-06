# Evaluation protocol

This page describes what the code computes. The clinical and imaging methods are in the article and
its Supplemental Material.

## Reference standard

Each patient has a lesion instance map: a NIfTI volume on the grid of the model input images in
which every lesion carries its own integer label (1, 2, ...). Lesion identity comes from the
neuroradiologists' review of the masks, not from an automated proximity rule, so two adjacent
lesions remain two lesions. The development cohort has 324 lesions in 300 patients (306 lesions in
the 287 patients with a 3D T1-weighted acquisition); the external test set has 79 lesions in 76
patients (73 in the 70 with a 3D T1). Masks are binarized before scoring.

The diagnostic basis of the reference standard differs between patients: histopathology where a
diagnostic specimen exists, radiologic diagnosis otherwise (`reference_standard` in
`data/patients.csv`, `diagnosis_basis` in `data/lesions.csv`). The code does not pool or weight the
two; subgroup analyses by basis are made by restricting the case list.

## Predicted clusters

The prediction is binarized and cropped to the bounding box of prediction and reference plus a 25 mm
margin, which is larger than any distance used below, so cropping cannot change a result. Connected
components are found with 26-connectivity, and components whose minimum voxel-to-voxel distance is
at most 20 mm are merged into one cluster. Distances are physical, taken from the image header, so
anisotropic voxels need no resampling, and merging is transitive.

In the primary analysis, merged CortSeer clusters smaller than 0.10 mL are then discarded. The
volume is the voxel count times the voxel volume from the header zooms, so the same physical
threshold applies at every resolution. The supplementary analysis applies no minimum size, and
`cortseer.sweep` repeats the scoring at minimum volumes from 0.025 to 2.0 mL. Dice and Jaccard
indices are computed on the whole binarized prediction, before the size filter.

## Detection

A cluster detects a lesion when the two share at least one voxel. A patient is detected when at
least one cluster detects at least one lesion; lesion sensitivity scores every lesion separately.
Cluster positive predictive value is pooled over patients, as true-positive clusters over all
predicted clusters, and a cluster spanning two lesions counts once. Clusters that detect no lesion
are false positives, reported per patient.

The code also computes a border-zone criterion (minimum distance between cluster and lesion at most
20 mm, the tolerance used by surface-based FCD detectors) in the `*_border` columns. It is kept for
comparison with other studies; the article uses the overlap criterion only.

## Voxelwise union

The union of the three configurations is the voxelwise OR of their binary predictions on the
reference grid, clustered and filtered like a single prediction. In patients it is computed only
where all three predictions exist and share the grid of the instance map (the 287 development and
70 external patients with 3D T1). In controls, T1 and T1+T2-FLAIR predictions are mapped onto the
T2-FLAIR grid by nearest-neighbour resampling through the image affines, without registration.

## Controls

A control is specific when no cluster remains after merging and filtering. Specificity is reported
with Wilson score intervals, overall and by source dataset.

## Statistics

Confidence intervals for patient sensitivity, lesion sensitivity and positive predictive value are
95% percentile bootstrap intervals with 10,000 iterations, resampling patients with replacement. For
lesion sensitivity and positive predictive value the numerators and denominators of a patient are
resampled together, so the correlation between lesions and clusters of the same patient is kept.
Seeds are fixed (0, 1 and 2 for patient sensitivity, lesion sensitivity and positive predictive
value of the first model of a run, increased by 100 for each further model), so every interval is
reproducible. Single proportions in controls, and the sweep, use Wilson score intervals.

Paired comparisons, between configurations and between CortSeer and MELD Graph, use the exact
two-sided McNemar test on the same patients or controls, as does the effect of the minimum cluster
volume on detection and on specificity. Configurations are compared in the common cohort of the 287
development patients (70 external patients) with a 3D T1-weighted acquisition; T2-FLAIR results
are also given for all 300 (76).

## MELD Graph

MELD Graph predictions (`prediction.nii.gz`, on the grid of the instance maps; mismatched grids are
rejected by the geometry check) are scored by the same code on the same instance maps. The 20 mm
merging of components applies to them as to CortSeer; the 0.10 mL minimum cluster volume does not,
because MELD Graph applies its own minimum cluster size. A control is a MELD Graph false positive
when MELD Graph reports any cluster.

The patient comparison follows the intended use of MELD Graph: every lesion of the patient is FCD,
a 3D T1 is available, and the patient was at least 4 years old. Age bins that straddle 4 years
would be excluded; none did. This leaves 126 development and 32 external patients. MELD Graph was
run with each input, T1 alone and T1 with T2-FLAIR, in every eligible patient of both cohorts. Each
CortSeer configuration is compared with the MELD Graph run on the same input (CortSeer T1 with MELD
Graph T1, CortSeer T1+T2-FLAIR with MELD Graph T1+T2-FLAIR); CortSeer T2-FLAIR has no MELD Graph
counterpart.

Per-lesion sensitivity, cluster positive predictive value and Dice were compared after the primary
analysis (post hoc, not corrected for multiple comparisons; `cortseer.meld_secondary`). Per-lesion
sensitivity uses the exact McNemar test on paired lesions. The two methods predict different
clusters, so the difference in positive predictive value is tested with a paired bootstrap of
patients (10,000 resamples; percentile interval of the difference and two-sided bootstrap P value).
Dice is compared with the Wilcoxon signed-rank test in the patients detected by both methods. The
external comparison resamples patients in the order of the contributing institution's pseudonym
keys; the development comparison in the order of the case names.

The control comparison uses the 172 Bonn, IDEAS and institutional controls with MELD Graph output
for both inputs. The 117 LEMON controls were excluded after processing (post hoc): their T1-weighted
images were acquired with MP2RAGE, whose background noise disrupts the FreeSurfer reconstruction
required by MELD Graph, and MELD Graph produced output in only 59 of them with T1 input and 46 with
T1+T2-FLAIR input. Their MELD Graph specificity is reported apart (`--separate-dataset`, default
LEMON).

## Age groups

Pediatric means 21 years or younger at the examination. Where ages are 5-year bins (Bonn, IDEAS),
a bin such as 21-25 years may or may not be pediatric, so patients are grouped as definitely
pediatric (bin entirely at or below 21 years; 71 internal patients), possibly pediatric (bin
starting at or below 21 years, including the definitely pediatric patients; 96) and adult (204).
External ages are exact, so only pediatric (28) and adult (48) patients are reported there.
Configurations with T1 are assessed in the patients with a 3D T1. In the FCD cohort above, each
CortSeer configuration is compared with MELD Graph on the same input by the exact McNemar test
within each group; these subgroup tests are small, exploratory and not corrected for multiplicity.
Patients younger than 4 years (upper bound of the age bin below 4 years, or the exact age; 2
internal and 9 external) are outside the intended use of MELD Graph and are reported for CortSeer
only.

## Lesion-level analyses

Lesion-level sensitivity by diagnosis group (`cortseer.diagnosis`, Table S5 and Figure S2) uses 95%
intervals from a bootstrap that resamples patients (10,000 iterations), because lesions of one patient
are not independent; the All lesions row repeats the intervals of the evaluation summary. MELD Graph is
reported only for the FCD lesions of the FCD comparison cohort. Dice among detected patients
(`cortseer.dice`, Figure S3) is compared between the three single configurations with the Wilcoxon
signed-rank test in patients detected by both, with Holm correction within each cohort. Volumes of
missed and detected lesions (`cortseer.missed_volume`) are compared with the two-sided Mann-Whitney U
test.

## Processing time

Processing time was measured in the Bonn, IDEAS and institutional controls processed by both methods
on one workstation. CortSeer time per case is the interval between consecutive output files of one
inference run per configuration; the first case of each run, which includes model loading, is
reported apart. MELD Graph time per run is the FreeSurfer reconstruction time recorded by
`recon-all` plus the run's share of the post-reconstruction time of its batch (last report of the
batch minus the last reconstruction end, divided by the runs in the batch). Because reconstructions
ran in parallel batches and the post-reconstruction time is a share of batch time, MELD Graph times
are approximate. Paired differences
per control are summarised by the median with a 95% percentile bootstrap interval (10,000
resamples).
