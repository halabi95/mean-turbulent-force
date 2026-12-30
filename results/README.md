# Results of the paper

Errors are relative L2 differences in percent with every cell counted once; lengths are in hill heights. `hill` is the
steepness α (`0p5` to `1p5`), `scheme` the convection scheme (first or second order). `python scripts/tables.py --paper`
prints the tables of the paper from these files.

| File | Content |
|---|---|
| `injections.csv` | one row per injection run. `force`: the injected force (names below); `ux`, `uy`: velocity errors against the exact injection of **t\*** at the same hill; `ux_dns`, `uy_dns`: against the DNS; `x_sep`, `x_reat`, `bubble`: separation and reattachment point and length of the main bubble on the lower wall (`x_sep` > `x_reat`: it runs through the periodic boundary) |
| `references.csv` | the same for the DNS, the exact injection and the k–ε model |
| `split.csv` | volume-weighted shares of the squared **t\*** (gradient part, divergence-free part, its flow-rate and driving part, cross term, and the same with Perot's wall condition); standard deviation of the pressure in units of U<sub>b</sub>²; correlations with the k–ε pressure gradient and with the pressure of the DNS |
| `scores.csv` | a priori R² of every model: `target` t (t\*) or w (its divergence-free part), `component` 1 (along the k–ε velocity) or 2 (across), `cells` trimmed (as in the paper: the component of **t\*** below its 99th percentile), all, volume (weighted by cell volume), or trimmed_w (for **w** only: the component of **w** below its 99th percentile) |
| `duct.csv` | the square duct: shares and errors as above, for the whole force and for its cross-section part (`section_`) |
| `finer_mesh.csv`, `finer_mesh_split.csv` | the refined mesh at α = 1.0 |
| `bulk_velocity.csv` | errors with the prescribed bulk velocity and with the average of the DNS |
| `second_solver_regions.csv`, `second_solver_nut.csv` | regional runs repeated with the second solver, and with the eddy viscosity cut or smoothed |
| `second_solver_edges.csv` | the curl removed from the outer flow for several positions of its upper edge (`upper_edge`: distance from the upper wall), and from the separation region for comparison |
| `tree_spread.csv` | velocity errors of the trees trained again, ten times, each time on another random 80 % of their training cells (`training` 1 to 10; 0: the forces of the paper), from the second solver |
| `correctors.csv`, `walls.csv`, `unsteady_channel.txt` | non-orthogonal corrections of the split; values at the walls (`y_plus_k_epsilon`: median y⁺ of the first cell along the lower wall, `y_plus_largest`: its largest value); the unsteady channel |

**Names of the forces.** A suffix `Sol` means the divergence-free part of a force.

| Force | |
|---|---|
| `none`, `tStarSol`, `tStarGrad`, `curl_all` | no force; divergence-free part **w** of **t\***; its gradient part; force rebuilt from the curl of **t\*** |
| `tStarSolD` | remainder of the split with Perot's wall condition |
| `sr0`–`sr4`, `sr_mean`, `lasso`, `pgrad_fit`, `trees`, `trees_p` | models trained on **t\***: symbolic regression (five seeds and their mean field), lasso, pressure-gradient fit, gradient-boosted trees, trees with the pressure gradient as further input |
| `trees_w`, `trees_p_w`, `lasso_w`, `lasso_P`, `const_w` | models trained on **w**; `lasso_P` is fitted through the projection, `const_w` is the constant force |
| `trees_w_…`, `trees_p_w_…` | the same trees with 200 or 800 iterations, depth 4 or 8, or other trimming rules |
| `tStar_cut_<region>`, `tStarSol_cut_<region>`, `tStarSolD_cut_<region>` | the force set to zero in a region |
| `curl_<region>`, `curl_trees_<region>` | the curl in the region set to zero, or taken from the trees trained on **w**; `_in` and `_out`: with the edges of the region moved |
| `curl_outer-flow-0.5h` | the outer flow cut 0.5h below the upper wall |
| `tStarSol_sr_separation` | **w**, with the symbolic-regression force in the separation region |
| `trees_w_no_curl_outer-flow` | trees trained on **w**, without their curl in the outer flow |
