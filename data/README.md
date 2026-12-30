# Derived fields of the paper

NumPy archives (`numpy.load`), one per hill or Reynolds number. Cells are in the order of the meshes in the toolkit
MachineLearningTurbulenceModels. Units are those of the cases: hill height h = 1, volume-averaged velocity
U<sub>b</sub> = 0.020188; forces are divided by U<sub>b</sub>²/h in the paper.

| File | Content |
|---|---|
| `hill_<α>.npz` | `C`, `V`: cell centres (x, y) and volumes; `row`: cells along the lower wall; `d_lower`, `d_upper`: wall distances; `U_ke`, `p_ke`, `dp_ke`, `nut_ke`: velocity, pressure, pressure gradient and eddy viscosity of the k–ε model; `X`, `names`: the ten input features; `e1`, `e2`: unit vectors along and across the k–ε velocity; `nut`, `tstar`: exact eddy viscosity and target **t\***; `phi`, `w`: its split, **t\*** = ∇φ + **w**; `w_perot`: the remainder with Perot's wall condition |
| `solution_<α>.npz` | `U_exact`, `p_exact`: solution with **t\*** injected; `U_w`, `p_w`: with **w** alone |
| `tree_forces_<α>.npz` | forces of the gradient-boosted trees, names as in `results/README.md`; `_so2`: trained for second-order convection |
| `duct_<Re>.npz` | `C`: position in the cross-section; `axis`: streamwise direction; `nut`, `tstar`, `phi`, `w`, solutions as above; `repaired`: for each cell the cell that replaces it along the symmetry planes |
| `symbolic_regression/` | `<component>_seed<k>.csv`: hall of fame of each PySR run; `selected.csv`: the expressions used in the paper |

Example: the share of **t\*** that the pressure absorbs at α = 1.0.

```python
import numpy as np
D = np.load("data/hill_1p0.npz")
V, t, w = D["V"][:, None], D["tstar"], D["w"]
print((V * (t - w) ** 2).sum() / (V * t ** 2).sum())        # 0.67
```

The fields are computed from the DNS of Xiao *et al.* (2020) for the hills and of Pinelli *et al.* (2010) for the duct, as
distributed with the toolkit; please cite them as well (see the main README).
