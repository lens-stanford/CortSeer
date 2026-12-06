# CortSeer

Evaluation and analysis code for CortSeer, a volumetric deep learning detector of
epilepsy-associated cortical lesions on brain MRI.

CortSeer is a set of three nnU-Net v2 models (T2-FLAIR, T1 and T1+T2-FLAIR input) trained by
fivefold cross-validation on 300 patients with 324 focal cortical lesions of several etiologies
(focal cortical dysplasia, epilepsy-associated tumors, gliosis, encephaloceles and others) from five
sources. It works on image voxels and needs no cortical surface reconstruction. Specificity was
measured in 289 lesion-free controls from four sources, and the models were tested on 76 patients
from an external institution. In patients with focal cortical dysplasia (126 development, 32
external) and in 172 controls, CortSeer was compared with MELD Graph run with the same inputs (T1,
and T1+T2-FLAIR).

The repository holds the `cortseer` Python package, which scores predictions against curated lesion
instance maps and computes the tables and figures of the article; the nnU-Net configuration
(`dataset.json`, `plans.json`) with the training and inference commands; per-case tables of the
open-dataset patients, lesions and controls, with the list of participants included from each
dataset; the published results, including per-case results for the open-dataset cases; and tests on
synthetic data that run offline. Trained model weights and the CortSeer desktop application are not
included.

## Repository layout

| Path | Contents |
| --- | --- |
| [`src/cortseer/`](src/cortseer/) | analysis package |
| [`scripts/reproduce_paper.sh`](scripts/reproduce_paper.sh) | all analysis steps of the article, in order |
| [`scripts/nnunet/`](scripts/nnunet/) | nnU-Net planning, training and inference commands |
| [`configs/nnunet/`](configs/nnunet/) | `dataset.json` and `plans.json` of the three models |
| [`data/`](data/) | participant list and per-case tables of the open-dataset patients, lesions and controls |
| [`results/`](results/) | published results |
| [`docs/`](docs/) | [evaluation protocol](docs/methods.md), [reproduction guide](docs/reproduce.md), [data dictionary](docs/data.md), [model training](docs/nnunet.md) |
| [`tests/`](tests/) | tests on synthetic data and on the released tables |

## Installation

Python 3.10 or later. The versions used for the article (Python 3.13.9, NumPy 2.3.5, SciPy 1.15.3,
pandas 3.0.5, NiBabel 5.4.2) are pinned in `requirements.txt`.

```bash
cd CortSeer
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

With conda: `conda env create -f environment.yml`, then `conda activate cortseer`.

Check the installation (about one minute, no data needed):

```bash
python -m unittest discover -s tests -t .
```

Training and inference need nnU-Net v2 and a GPU; see [docs/nnunet.md](docs/nnunet.md).

## Quick start

Score the predictions of one or more models against lesion instance maps:

```bash
python -m cortseer.detection --instance-dir INSTANCE_MAPS --flat-predictions T2-FLAIR=PREDICTIONS --min-cluster-ml 0.10 --out OUTPUT
```

`INSTANCE_MAPS` holds one `<case>.nii.gz` per patient, with each lesion labelled by its own integer;
`PREDICTIONS` holds binary `<case>.nii.gz` predictions on the same grid. The run validates inputs
and geometry, runs a synthetic self-test, and writes per-case, per-cluster and per-lesion results,
a summary with bootstrap confidence intervals, a log and a provenance manifest. For nnU-Net
cross-validation folders use `--predictions MODEL=RESULTS_FOLDER`. Controls:

```bash
python -m cortseer.controls --controls T2-FLAIR=CONTROL_PREDICTIONS --min-cluster-ml 0.10 --out OUTPUT
```

Each module prints its options with `--help`.

## Evaluation protocol

Predicted voxels are grouped into connected components (26-connectivity), and components whose
nearest voxels are at most 20 mm apart are merged into one cluster. The merging applies to every
prediction scored, CortSeer and MELD Graph alike. For CortSeer only, merged clusters smaller than
0.10 mL are then discarded; MELD Graph keeps its own thresholds and minimum cluster size. A cluster
detects a lesion when the two share at least one voxel. The 20 mm border-zone criterion of
surface-based FCD detectors is computed alongside for reference but is not used in the article.
Sensitivity is reported per patient (primary end point) and per lesion; positive predictive value
is pooled over clusters, and specificity is the proportion of controls with no predicted cluster.
95% confidence intervals come from 10,000 bootstrap resamples of patients; specificity uses Wilson
score intervals, and paired comparisons use the exact McNemar test. The full description is in
[docs/methods.md](docs/methods.md).

The 117 LEMON controls were excluded from the MELD Graph comparison after processing (a post hoc
decision), because their MP2RAGE T1-weighted images disrupted the FreeSurfer reconstruction that
MELD Graph requires; their MELD Graph results are reported apart. Results without the minimum
cluster volume, and across volumes from 0.025 to 2.0 mL, are a supplementary sensitivity analysis.

## Reproducing the article

| Article | Module |
| --- | --- |
| Table 1 | `cortseer.characteristics` |
| Table 2 | `cortseer.detection`, `cortseer.controls`, `cortseer.tables` |
| Table 3 | `cortseer.detection`, `cortseer.tables` |
| Table 4, patient-level sensitivity and specificity | `cortseer.detection`, `cortseer.fcd_comparison`, `cortseer.controls_comparison` |
| Table 4, per-lesion sensitivity, positive predictive value and Dice | `cortseer.meld_secondary` |
| Figure 5 | `cortseer.figure` |
| Results, pediatric performance | `cortseer.age_groups` |
| Table S2, paired comparisons of configurations | `cortseer.tables` |
| Table S3 and Figure S1, minimum cluster volume | `cortseer.sweep` |
| Table S4, lesion sensitivity by subgroup | `cortseer.tables` |
| Table S5 and Figure S2, lesion sensitivity by diagnosis and model | `cortseer.diagnosis` |
| Tables S6 and S7, MELD Graph eligibility and specificity by source | `cortseer.fcd_comparison`, `cortseer.controls_comparison` |
| Tables S8 and S9, processing time | `cortseer.processing_time`, `cortseer.time_difference` |
| Section S11 and Figure S3, Dice by configuration | `cortseer.dice` |
| Section S12, volume of missed and detected lesions | `cortseer.missed_volume` |

Table S1 (report-screening terms for MR-RATE) describes case identification, and Figures S4 and S5
show images of missed lesions and false-positive clusters; neither is computed by this code. [`scripts/reproduce_paper.sh`](scripts/reproduce_paper.sh) runs all analysis steps.
Inputs, outputs and the checks against the published files are listed in
[docs/reproduce.md](docs/reproduce.md).

## Data availability

[`data/participants.csv`](data/participants.csv) lists every participant included from the public
datasets (252 patients and 270 controls), with the identifier used in this study and the identifier
in the source dataset. Per-case tables with demographics, imaging characteristics and diagnoses are
provided for the same cases in [`data/`](data/), together with the per-control outcome of every
method. Images are available from the source datasets under their own terms of use:

| Dataset | Content | Cases in this study | Source |
| --- | --- | --- | --- |
| Bonn | presurgical MRI of people with epilepsy and FCD type II, and controls | 75 patients, 85 controls | https://doi.org/10.1038/s41597-023-02386-7 |
| IDEAS | MRI of people who had epilepsy surgery, and controls | 31 patients, 68 controls | https://doi.org/10.1111/epi.18192 |
| MR-RATE | brain and spine MRI with paired radiology reports (Istanbul Medipol University) | 119 patients | https://huggingface.co/datasets/Forithmus/MR-RATE |
| UCSF-PDGM | preoperative diffuse glioma MRI | 27 patients | https://doi.org/10.7937/TCIA.BDGF-8V37 |
| LEMON | healthy volunteers (MPI-Leipzig Mind-Brain-Body) | 117 controls | https://doi.org/10.18112/OPENNEURO.DS000221.V1.0.0 |

Images from the institutional cohort (48 patients and 19 controls) and the external test set
(76 patients) cannot be shared because of institutional ethics and privacy restrictions; these cases
enter the published results in aggregate only. Lesion masks and model predictions are not
distributed. The trained models and the CortSeer application are not publicly available at this
time; research access may be requested from the corresponding author of the article.

## Intended use

Research use only. CortSeer has not been cleared or approved by any regulatory body. It was
developed for 3D T2-FLAIR (with optional 3D T1-weighted) brain MRI of patients with focal epilepsy
in whom a cortical lesion is suspected, and its output requires review by a neuroradiologist. It was
not evaluated for resection cavities, hippocampal sclerosis or lesions confined to the hippocampus
or amygdala, periventricular nodular heterotopia, purely subcortical, cerebellar or brainstem
lesions, or lesions that need other sequences to be seen. No scanner harmonization is applied, and
specificity differed between the control sources (`results/controls/controls_specificity_by_source.csv`),
so false-positive rates on scanners not represented in the study may differ. The controls were
mostly healthy volunteers, so specificity in clinical populations may be lower.

## Citation

The article is under review; the citation will be added on publication.

Citation metadata for the software is in [`CITATION.cff`](CITATION.cff).

## License

[PolyForm Noncommercial License 1.0.0](LICENSE): free for noncommercial use, including research
and education; commercial use requires a separate license from the authors. See also
[`NOTICE`](NOTICE).

## Contact

Questions and bug reports: please open an issue in this repository.
