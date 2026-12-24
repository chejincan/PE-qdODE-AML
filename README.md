# PE-qdODE-AML

Official reproducible code for **Permutation-equivariant sparse identification of quasi-dynamic ODE networks under allometric collinearity**.

This repository contains the synthetic benchmarks, NHANES oral-microbiome analysis, and figure-generation scripts for the PE-qdODE framework. PE-qdODE combines an integral Legendre operator, a strongly convex group elastic-net penalty, an optional correlation-weighted graph Laplacian regularizer, and restarted FISTA to remove column-order bias from sparse quasi-dynamic ODE network reconstruction.

## Repository contents

| File | Description |
| --- | --- |
| `sim_pe_qdode.py` | Synthetic collinear qdODE simulator, integral block construction, PE-qdODE/FISTA and baseline solvers, and a standalone verification figure. |
| `run_aml_full_experiments.py` | Theorem 3 slope-1 check, NHANES oral-microbiome preprocessing and network reconstruction, and the three-panel NHANES figure. |
| `reproduce_v4_experiments.py` | Main reproduction driver: Table 1 ablation, collinearity sweep, NHANES forward/reverse column-order check, and Figures 1-2. |
| `generate_v5_figures.py` | Polished Figure 1 and Figure 2 generation from metrics and cached network results. |
| `generate_v5_fig2_backbone.py` | Redesigned Figure 2 with signed top-8 backbone networks. |
| `v6_metrics.json` | Frozen numerical results reported in the manuscript, provided as a reference for verification. |
| `requirements.txt` | Python dependencies. |
| `LICENSE` | MIT license. |

## Requirements

The code was developed and tested with Python 3.11. Create an isolated environment and install the dependencies:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS:        source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Input data

The synthetic experiments are fully self-contained and use fixed random seeds. The empirical analysis uses the U.S. CDC NHANES 2009-2012 oral microbiome data, which are public but are not redistributed in this repository.

Download the genus count table (`dada2rb-genus-count.txt`) and the taxonomy annotation table (`dada2rb-taxonomy-annotate.txt`) from the [NHANES Oral Microbiome page](https://wwwn.cdc.gov/Nchs/Nhanes/Omp/) and place them in:

```text
<INTER_DIR>/nhanes/dada2rb-genus-count.txt
<INTER_DIR>/nhanes/dada2rb-taxonomy-annotate.txt
```

The analysis keeps samples with at least 10,000 reads (`N = 9,349`) and selects the 20 most abundant named genera.

## Path configuration

The scripts retain the absolute `INTER_DIR` and `OUT_DIR` constants used for the manuscript run. Before running, replace both constants at the top of the relevant scripts with local directories:

```python
INTER_DIR = "/working_dir/c_5ce4fcde7ba92066/artifacts/file_generation/ttl=63d/intermediate"
OUT_DIR = "/working_dir/c_5ce4fcde7ba92066/artifacts/file_generation/ttl=63d/output"
```

Use the same pair of paths in all scripts. `INTER_DIR` is the working-data directory containing `nhanes/` and any generated caches; `OUT_DIR` stores raster figure exports.

## Reproduction sequence

Run the scripts from the repository root so that local modules are importable.

### 1. Optional synthetic verification

```bash
python sim_pe_qdode.py
```

This writes `pe_qdode_aml_verification.png` and `pe_qdode_summary.json` to `OUT_DIR`.

### 2. Main v4/v6 experiments

```bash
python reproduce_v4_experiments.py
```

This performs the Table 1 ablation, the collinearity sweep, and the NHANES forward/reverse analysis. It writes `v4_metrics.json`, vector PDFs (`fig1_synth.pdf`, `fig2_nhanes.pdf`), and 300-dpi PNGs to the configured directories. `v6_metrics.json` in this repository is the frozen reference version of these results.

### 3. Polished v5 figures

```bash
python generate_v5_figures.py
python generate_v5_fig2_backbone.py
```

`generate_v5_figures.py` reads `<INTER_DIR>/v4_metrics.json`, computes or loads network caches, and writes `fig1_synth.pdf`, `fig2_nhanes.pdf`, and the 400-dpi PNG exports. `generate_v5_fig2_backbone.py` reuses the generated `v5_plot_cache.npz` and builds the signed top-8 backbone version of Figure 2.

The NHANES-only experiment can also be run directly:

```bash
python run_aml_full_experiments.py
```

## Reported reference results

The reference values in `v6_metrics.json` include:

- LASSO-qdODE cyclic BCD: first-indexed versus last-indexed cluster out-degree `1.843` versus `1.383` (`+33.3%` index-order bias).
- PE-qdODE-Lap FISTA: permutation discrepancy `<= 1.24e-14` on the synthetic benchmark and `3.26e-16` on NHANES.
- NHANES oral microbiome: `N = 9,349` samples, `p = 20` genera.
- PE-qdODE-Lap top NHANES out-degree genera: Rothia, Actinomyces, Veillonella, Streptococcus, and Prevotella_7.

Exact floating-point values can differ slightly across BLAS, NumPy, and CPU environments.

## Citation

If you use this code, please cite the companion manuscript:

> Che, J. Permutation-equivariant sparse identification of quasi-dynamic ODE networks under allometric collinearity.

## Contact

Jincan Che, Division of Health Statistics, School of Public Health, Hebei Medical University, Shijiazhuang, P. R. China.

Email: chejincan@hebmu.edu.cn

## License

Released under the MIT License. See [LICENSE](LICENSE).
