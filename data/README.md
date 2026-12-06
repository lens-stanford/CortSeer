# Per-case tables

Curated open-dataset cases of the study: `participants.csv` (list of the 252 patients and 270
controls included from each public dataset, with the identifier in the source dataset),
`patients.csv` (252 patients), `lesions.csv` (268 lesions),
`controls.csv` (270 controls), `meld_controls.csv` (MELD Graph outcome per control and input) and
`control_results.csv` (outcome of every CortSeer configuration and MELD Graph input per control).
Column definitions and sources: [docs/data.md](../docs/data.md). Per-case detection results of the
patients are in `results/internal/per_case_open_datasets` (CortSeer) and
`results/comparison/per_case_open_datasets` (MELD Graph).

Ages are given as reported by each source: exact years (MR-RATE, UCSF-PDGM) or 5-year bins (Bonn,
IDEAS, LEMON), with the bin bounds and midpoint. For IDEAS controls in the open-ended categories
">55" (11 controls) and "<20" (2 controls), 57 and 17 years are used for the median. Ages are unknown
for two LEMON controls, so control age statistics in the article use 287 of 289 controls. Pediatric
status (21 years or younger) is given as definite and possible, because some bins span 21 years.

Histopathology: `specimen_available` marks patients with a surgical specimen and
`histopathology_diagnostic` those whose specimen gave a histopathologic diagnosis. In the full
development cohort these are 116 and 114 of 300 patients (two institutional specimens were
non-diagnostic); in the open-dataset cases listed here the two columns agree.

The 48 institutional patients, 19 institutional controls and 76 external patients are not listed,
because their images cannot be shared under institutional ethics and privacy restrictions (see the
README); these tables therefore reproduce the published numbers only in combination with the
aggregate results in `results/`.
