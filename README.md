# GeoSPDNet: A Deep Riemannian Network for Modeling the Temporal Evolution of EEG Signals

Lucas Heck dos Santos (UFABC) and Denis Gustavo Fantinato (UNICAMP)

This repository contains the official implementation of [GeoSPDNet](src/models.py) for motor imagery classification.

## Overview

GeoSPDNet tracks changes throughout an EEG trial using a sequence of symmetric positive definite (SPD) covariance matrices and three complementary branches.

- **Global** features describe the final covariance state, which spans the entire trial.
- **Transition** features capture changes between consecutive states as each window expands.
- **Local** features summarize covariance patterns in short, nonoverlapping windows.

These branches features are concatenates and passed to a linear classifier.

![GeoSPDNet architecture showing the global, transition and local branches feeding the classifier](figures/architecture.png)

## Cross-session results

The following results are averaged accuracy over seeds (1, 42 and 93) for each subject, then over subjects for each dataset.

| Dataset                                                     | Subjects | Accuracy |
| ----------------------------------------------------------- | -------: | -------: |
| [BNCI2014-001](results/main/bnci2014-001_cross_session.csv) |        9 |   83.14% |
| [BNCI2015-001](results/main/bnci2015-001_cross_session.csv) |       12 |   88.12% |
| [Pan2023](results/main/pan2023_cross_session.csv)           |       14 |   74.37% |
| [Shin2017A](results/main/shin2017a_cross_session.csv)       |       29 |   76.90% |

## Within-session results

In here we used ten-fold stratified cross-validation within each session, averaging fold accuracies over seeds 1, 42 and 93 for each subject, then across subjects.

| Dataset                                                      | Subjects | Session 1 | Session 2 | Session 3 |   Mean |
| ------------------------------------------------------------ | -------: | --------: | --------: | --------: | -----: |
| [BNCI2014-001](results/main/bnci2014-001_within_session.csv) |        9 |    82.51% |    85.54% |         — | 84.03% |
| [BNCI2014-002](results/main/bnci2014-002_within_session.csv) |       14 |    84.49% |         — |         — | 84.49% |
| [BNCI2015-001](results/main/bnci2015-001_within_session.csv) |       12 |    89.40% |    92.21% |         — | 90.81% |
| [Pan2023](results/main/pan2023_within_session.csv)           |       14 |    76.67% |    84.07% |         — | 80.37% |
| [Shin2017A](results/main/shin2017a_within_session.csv)       |       29 |    65.06% |    72.82% |    71.38% | 69.75% |

## Installation

Install [uv](https://docs.astral.sh/uv/) and Git, then run `uv sync` from the repository root. MOABB downloads recordings on demand.

## Reproducing the experiments

To train GeoSPDNet on BNCI2014-001 subject 1 and evaluate it on the held-out session, run

```bash
uv run python main.py 'subjects=[1]' 'seeds=[1]'
```

Neural networks use CUDA by default. Append `device=cpu` for CPU training or `cuda_graph=true` for [CUDA Graph acceleration](https://github.com/spdlearn/spdlearn_kernel) on Linux with an NVIDIA GPU, `nvcc` and a C++ compiler.

To reproduce the within-session results for one dataset with CUDA Graphs, run

```bash
uv run python main.py dataset=BNCI2014-001 evaluation=within_session cuda_graph=true
```

### Cross-session and within-session evaluation

The [reproduction script](reproduce.sh) runs all six implemented models. It accepts the Shin2017A dataset terms by default. Set `GEOSPDNET_ACCEPT_SHIN=false` to skip that dataset.

```bash
./reproduce.sh --cross   # Cross-session evaluation and ablations (Tables III and IV)
./reproduce.sh --within  # Ten-fold cross-validation within each session (Table II)
./reproduce.sh --all     # Both protocols and ablations
```


## Citation

If you use GeoSPDNet in your research, please cite the manuscript listed in [CITATION.cff](CITATION.cff).

## License

The code is available under the [BSD 3-Clause License](LICENSE). EEG datasets retain their own terms.
