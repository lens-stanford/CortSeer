# Changelog

## 1.2.0 (2026-12-05)

- `data/participants.csv`: list of the 252 patients and 270 controls included from the public
  datasets, with the identifier of each participant in the source dataset.
- Documentation follows the numbering of the submitted article: Figure 5 (detection performance);
  Tables S2 to S9; Figures S1 to S3 (computed) and S4 to S5 (images, not computed); Sections S5 to
  S12.
- Data availability aligned with the article: images of the institutional cohort and the external
  test set cannot be shared because of institutional ethics and privacy restrictions.
- No change to the analysis code or to the published results.

## 1.1.0 (2026-11-07)

- `cortseer.meld_secondary`: per-lesion sensitivity (exact McNemar), cluster positive predictive
  value (paired patient-level bootstrap) and Dice (Wilcoxon signed-rank) of CortSeer and MELD Graph
  in the FCD comparison cohorts (Table 4).
- `cortseer.diagnosis`: lesion-level sensitivity by diagnosis group and model, internal and external
  testing, with the dot-and-interval plot (Table S9, Figure S3).
- `cortseer.dice`: Dice by configuration with paired Wilcoxon tests and Holm correction (Figure S4).
- `cortseer.missed_volume`: volume of missed and detected lesions, Mann-Whitney U test (Section S10).
- `cortseer.fcd_comparison`: optional `--case-order` for the resampling order; exclusions are counted
  in the order of Table S5 (age first, then the 3D T1-weighted acquisition).
- MELD Graph T1 outcome of one Bonn control corrected to a false positive (one cluster, run on another
  computer); MELD Graph T1 specificity in the 172 head-to-head controls is 103/172.
- Documentation follows the final numbering of the article (Figure 4; Tables S7 and S8, processing
  time; Table S9; Figures S1 to S4). Table 1 of the external test set is written by
  `cortseer.characteristics`.

## 1.0.0 (2026-10-29)

Release accompanying the submitted article.

- `cortseer.detection`: voxelwise scoring against curated lesion instance maps, 20 mm cluster merging,
  optional minimum cluster size in voxels or mL (from header zooms), overlap and 20 mm border-zone
  criteria, patient-level bootstrap intervals, synthetic self-test and provenance manifest.
- `cortseer.controls`: specificity in lesion-free controls, with nearest-neighbour resampling of the
  union onto the T2-FLAIR grid.
- `cortseer.controls_comparison`: specificity of CortSeer and MELD Graph in the same controls, by
  source dataset, and one row of outcomes per control.
- Tables, FCD comparison with MELD Graph, minimum cluster-volume sweep, performance figure,
  participant characteristics, detection by age group, processing time (including the MELD Graph
  post-reconstruction time per batch).
- Per-case tables for the open-dataset cases, per-control outcomes, and the published aggregate
  results. The results without size filter for the external test set use the current instance maps
  (79 lesions).
