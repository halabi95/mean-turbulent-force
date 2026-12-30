# Which part of the mean turbulent force drives the mean flow?

Code and data for

> H. El Halabi and Y. Takahashi, *Which part of the mean turbulent force drives the mean flow? Consequences for
> data-driven Reynolds-force closures*, manuscript in preparation (2026).

The code and data are archived at Zenodo: [doi:10.5281/zenodo.25799963](https://doi.org/10.5281/zenodo.25799963).

Data-driven closures are often trained on the force **t\*** that corrects a mean-flow equation. The gradient part of such a
force is absorbed by the pressure and cannot change the velocity. This repository contains

- **`projectRFV`**, an OpenFOAM utility that splits any force field into a gradient and a divergence-free part with the
  discrete operators of the solver, so that injecting the divergence-free part alone gives the same velocity;
- the scripts of the paper: targets, models, about 500 flow solutions on five periodic hills and a square duct, a second,
  independent solver, and all figures and tables;
- the results of the paper as tables, and the derived fields: **t\***, its potential and divergence-free part, the converged
  solutions and the forces of the learned models.

| Folder | Content |
|---|---|
| `utilities/projectRFV/` | the split utility (C++, OpenFOAM v2412) |
| `scripts/` | steps 1 to 8 as shell scripts, the Python code they use, `figures.py` and `tables.py` |
| `results/` | the results of the paper (CSV), described in [`results/README.md`](results/README.md) |
| `data/` | the derived fields (NumPy) and the expressions of the symbolic regression, described in [`data/README.md`](data/README.md) |
| `figures/` | the figures of the paper |

## Tables and figures without running anything

With Python 3.11 and the packages of `environment.yml`:

```bash
conda env create -f environment.yml && conda activate mean-turbulent-force
python scripts/tables.py --paper        # all tables, from results/
python scripts/figures.py --paper       # all figures, from results/ and data/
```

## Installation for new runs

1. **OpenFOAM v2412** (openfoam.com).
2. **The toolkit MachineLearningTurbulenceModels**, which holds the test cases with the DNS fields, the turbulence model `evRFV` that
   injects a force, and the utilities that compute **t\***. Put it next to this repository:
   ```bash
   git clone https://github.com/mthsmcd/MachineLearningTurbulenceModels.git
   source /usr/lib/openfoam/openfoam2412/etc/bashrc
   (cd MachineLearningTurbulenceModels && ./Allwmake)
   ```
3. **The split utility**:
   ```bash
   (cd mean-turbulent-force/utilities/projectRFV && wmake)
   ```
4. For the mesh check and the pressure of the DNS only: the DNS database of Xiao *et al.*, also next to this repository
   (760 MB; the rest of the database is not needed):
   ```bash
   git clone --depth 1 --filter=blob:none --sparse https://github.com/xiaoh/para-database-for-PIML.git
   git -C para-database-for-PIML sparse-checkout set pehill-5-cases-DNS
   ```

Other locations are set in `scripts/settings.sh` or with the variables `MTF_TOOLKIT`, `MTF_DNS`, `OF_BASHRC` and `MTF_WORK`
(cases, runs and new results; `work/` by default). `NJOBS` is the number of OpenFOAM processes at the same time (6).

## The split on its own

`projectRFV` works in any case with a force field in `0/`, for example the hill at α = 1.0 after step 1:

```bash
cd work/cases/hill_1p0
projectRFV -time 0                      # splits 0/tStar, takes seconds
```
```
tStar = grad(tStarPot) + tStarSol
  share of |tStar|^2, gradient part:        0.671753
  share of |tStar|^2, divergence-free part: 0.276941
  ...
```

It writes the potential `tStarPot`, the divergence-free part `tStarSol`, and `tStarDrv`, the divergence-free part without the
uniform-flow (flow-rate) part. To see that the gradient part does not matter, inject `tStarSol` in place of `tStar`: the
velocity stays the same to about 0.01 %, and the pressure changes by `tStarPot`. `projectRFV -help` and the header of
[`projectRFV.C`](utilities/projectRFV/projectRFV.C) describe the options: another field, Perot's wall condition, and a force
rebuilt from its curl outside a mask.

## Reproducing the paper

Every step can be started again after an interruption: finished work is skipped. Times are for six cores.

| Step | What it does | Flow solutions | Time |
|---|---|---|---|
| `bash scripts/1_base_cases.sh` | eddy viscosity, **t\***, split and exact injection for each hill | 5 | 1 h |
| `bash scripts/2_models.sh` | trains and scores the models, splits their forces | – | minutes |
| `bash scripts/3_regions.sh` | forces of the regional tests | – | minutes |
| `bash scripts/4_runs.sh` | all injections on the five hills | 434 | 2 h with pypardiso, otherwise 2 days |
| `bash scripts/5_second_order.sh` | the main results with second-order convection | 30 | 3 h |
| `bash scripts/6_finer_mesh.sh` | the mesh check at α = 1.0 | 14 | half a day |
| `bash scripts/7_duct.sh` | the square duct at six Reynolds numbers | 12 | 1 h |
| `bash scripts/8_checks.sh` | bulk velocity, second solver, trees trained again, non-orthogonal corrections, unsteady channel | 10 | 2 h |
| `python scripts/tables.py`, `python scripts/figures.py` | tables and figures from your own runs | – | seconds |

The new results are written to `work/results`, in the same format as `results/`. All steps together need about 10 GB. For a
first impression, one hill is enough: `bash scripts/1_base_cases.sh 1p0` (half an hour) should report a gradient part of
0.671753 and, for the exact injection, errors of 0.74 % (U<sub>x</sub>) and 3.20 % (U<sub>y</sub>) against the DNS.

| In the paper | Steps | Result file |
|---|---|---|
| Table I | 1 | `references.csv` |
| Figs. 1, 4 and 11 | 1 | `data/hill_<α>.npz`; the regions are defined in `scripts/common.py` |
| Table II, Figs. 2 and 3 | 1, 4 (group `split`), 8 for the DNS pressure | `split.csv`, `data/solution_<α>.npz` |
| Table III, Fig. 5 | 2 | `scores.csv` |
| Tables IV, VIII, IX, X, Figs. 6 and 7 | 2, 4 (groups `models`, `variants`), 8 for the last rows of Table X | `injections.csv`, `scores.csv`, `tree_spread.csv` |
| Table V, Figs. 8 and 9 | 3, 4 (group `regions`) | `injections.csv` |
| Table XI | 8 | `second_solver_edges.csv` |
| Table VI, Fig. 10 | 7 | `duct.csv` |
| Robustness: convection scheme, mesh, second solver, eddy viscosity, split | 5, 6, 8 | `injections.csv`, `finer_mesh.csv`, `second_solver_regions.csv`, `second_solver_nut.csv`, `correctors.csv` |
| Bulk velocity; unsteady channel | 8 | `bulk_velocity.csv`; `unsteady_channel.txt` |

**What repeats exactly and what does not.** The chain was repeated from the public data on a second computer, with another
build of OpenFOAM v2412; `python scripts/compare.py` prints such a comparison for your own results.

- The shares of the split, the scores of all models but the trees, the exact injections at α = 0.5 to 1.2 and the duct at
  Re = 3500 agree with `results/` in all printed digits.
- A run ends where its residuals fall below 10⁻⁷, so that its last digits depend on its start. 101 runs from predicted solutions
  agree with those of the paper, which mostly started from the exact injection, to within 0.04 (U<sub>x</sub>) and 0.08
  (U<sub>y</sub>) percentage points, and at α = 1.5, where convergence is slowest, to within 0.12 and 0.27.
- The gradient-boosted trees change with the smallest differences in their inputs and with the version of scikit-learn. Trained
  again on the same cells, their R² changes by up to 0.07 at a single hill, and the velocity error of their runs, divided by the
  error without a force, by up to 0.3; trained on a random 80 % of the cells, by up to 0.6. `scripts/tree_spread.py` measures this
  spread (Table X). The forces of the trees used in the paper are
  part of `data/`; with `MTF_PAPER_TREES=1`, step 2 uses them instead of training new ones.

**Compiler.** In the conda-forge build of OpenFOAM v2412 (GCC 13, `-O3`), the transpose of a temporary tensor field is wrong in
every second element. Two-dimensional cases are not affected, but the exact injection in the duct then misses the DNS by 1.6 %
instead of 0.03 %, and step 7 says so. The packages of openfoam.com, used for the paper, do not have this problem. With the
function compiled with `-O2`, the conda-forge build gives the values of the paper.

## Sources, licence and citation

- The test cases, the DNS fields on the RANS meshes, the model `evRFV` and the utilities for ν<sub>t</sub> and **t\*** come from
  the toolkit [MachineLearningTurbulenceModels](https://github.com/mthsmcd/MachineLearningTurbulenceModels) of
  B. P. Brener, M. A. Cruz, M. S. S. Macedo and R. L. Thompson (GPL-3.0; [doi:10.1007/s40314-023-02547-9](https://doi.org/10.1007/s40314-023-02547-9),
  [doi:10.1002/fld.5284](https://doi.org/10.1002/fld.5284)). It is not copied here.
- The DNS of the hills are those of H. Xiao, J.-L. Wu, S. Laizet and L. Duan
  ([doi:10.1016/j.compfluid.2020.104431](https://doi.org/10.1016/j.compfluid.2020.104431),
  [database](https://github.com/xiaoh/para-database-for-PIML)), those of the duct of A. Pinelli *et al.*
  ([doi:10.1017/S0022112009992242](https://doi.org/10.1017/S0022112009992242)). Please cite them if you use the fields derived
  from them. No DNS fields are copied here.
- The features and the model classes are those of an earlier preprint
  ([doi:10.2139/ssrn.7272341](https://doi.org/10.2139/ssrn.7272341)). The wall distance in the feature q9 has been corrected
  since then and all models were trained again, so the scores differ from those given there.

Code and data are distributed under the [GNU General Public License, version 3 or later](LICENSE). The files in
`figures/` are the figures of the paper and are not covered by this licence; `scripts/figures.py` draws them again. To cite the
code and the data, see [`CITATION.cff`](CITATION.cff).
