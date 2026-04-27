# Hard Possibilistic C-Means: An Empirical Study of Noise, Overlap, and Rejection

This repository contains the code accompanying the paper:

> **Hard Possibilistic C-Means: An Empirical Study of Noise, Overlap, and Rejection**
> Paritosh Tiwari, James C. Bezdek, Thomas A. Runkler, Punit Rathore.
> *FUZZ-IEEE 2026.*

The Hard Possibilistic C-Means (HPCM) algorithm of Bezdek and Runkler replaces forced cluster assignments with binary typicalities, allowing a point to belong to multiple clusters (overlap) or to none (rejection). The scripts here reproduce the controlled synthetic experiments, the noise-sensitivity study of the scale parameter η, and the set-valued evaluation on real-world datasets reported in the paper.

## Repository layout

### Algorithm implementations
| File | Algorithm |
| --- | --- |
| `hpcm.py` | Hard Possibilistic C-Means (HPCM) |
| `hcm_baseline.py` | Hard C-Means / k-means (Lloyd's algorithm) |
| `fcm_baseline.py` | Fuzzy C-Means (Bezdek, 1981) |
| `pcm_vanilla.py` | Possibilistic C-Means (Krishnapuram & Keller, 1993) |
| `single_linkage_baseline.py` | Single-linkage agglomerative clustering |
| `ward_baseline.py` | Ward's method agglomerative clustering |

### Experiment scripts
| File | Reproduces |
| --- | --- |
| `compare_clustering_algorithms.py` | **Figure 1** &mdash; HCM / FCM / PCM / HPCM on three well-separated 2D Gaussian clusters (Section II baseline). Also produces single-linkage and Ward panels for reference. |
| `compare_hcm_hpcm_sep.py` | **Figures 2, 3, 4** &mdash; Section III experiments: (1) clean two-cluster data, (2) two clusters with uniform background noise, (3) 100×100 synthetic image with salt-and-pepper noise. |
| `noise_eta_experiment.py` | **Figure 5** &mdash; Section IV.A noise-sensitivity study of the η scale parameter (single Gaussian + increasing uniform background noise). |
| `run_uci_hpcm_benchmark.py` | **Table II** &mdash; Section IV.C HPCM evaluation on Iris, Wine, Glass, Ecoli, Yeast with set-valued metrics (coverage, singleton rate, singleton accuracy, penalized set accuracy, mean set size). |
| `hcm_table2_compare.py` | **Table II (HCM Acc column)** &mdash; HCM Hungarian-matched accuracy on the same five datasets. |

## Requirements

- Python 3.9+
- See `requirements.txt`:
  - `numpy`, `scipy`, `scikit-learn`, `matplotlib`, `seaborn`
  - `ucimlrepo` (used by `run_uci_hpcm_benchmark.py`; OpenML via scikit-learn is also used for Glass/Ecoli/Yeast)

Install:
```bash
pip install -r requirements.txt
```

## Reproducing the paper

Run scripts from the repository root (so that the algorithm modules can be imported).

### Figure 1 (Section II baseline)
```bash
python compare_clustering_algorithms.py
```
Writes `cluster_<algorithm>.pdf` files in the current directory.

### Figures 2, 3, 4 (Section III &mdash; Experiments 1, 2, 3)
The script writes its outputs to `plots/phase2/`. Create that directory first:
```bash
mkdir -p plots/phase2
python compare_hcm_hpcm_sep.py
```
Outputs include `task1_*.pdf` (Experiment 1, Figure 2), `task2_*.pdf` (Experiment 2, Figure 3), and `task3_*.pdf` (Experiment 3, Figure 4).

### Figure 5 (Section IV.A &mdash; η sensitivity to noise)
```bash
python noise_eta_experiment.py
```
The script creates `plots/noise_study/` automatically and writes per-noise-level scatter PDFs along with `noise_eta_inflation.pdf`, `noise_eta_radius.pdf`, and `noise_centroid_shift.pdf` (the panels in Figures 5c–5e).

### Table II (Section IV.C &mdash; real-world benchmark)
HPCM columns:
```bash
python run_uci_hpcm_benchmark.py
```
Defaults run all five datasets (`iris wine glass ecoli yeast`) with 10 random seeds. Useful flags:
- `--datasets iris wine` to restrict the dataset list
- `--n_seeds 10` to set the seed count
- `--test` for a quick smoke test on Iris

HCM Acc reference column:
```bash
python hcm_table2_compare.py
```

## Notes on outputs and randomness

- HPCM is deterministic given a data permutation; the only source of variability across seeds in `run_uci_hpcm_benchmark.py` is the row permutation that drives the sequential leftover-mask initialization. As reported in the paper, repeated runs typically produce the same fixed point on these datasets.
- HCM (k-means) accuracy in `hcm_table2_compare.py` is averaged over 10 random initializations and reported with standard deviation, following the usual evaluation protocol.

## Citation

If you use this code, please cite the FUZZ-IEEE 2026 paper above and the original HPCM paper:

> J. C. Bezdek and T. A. Runkler, "Geometric foundations of possibilistic clustering: A hard possibilistic clustering algorithm," *Fuzzy Sets and Systems*, p. 109775, 2026.
