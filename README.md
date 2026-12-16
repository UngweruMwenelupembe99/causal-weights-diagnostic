# causal-weights-diagnostic

Code and data for the paper:

> Mwenelupembe, P.K., Javanmardi, E. *When do causal weights matter? A decision-region diagnostic for DEMATEL-weighted optimisation, with an application to concrete block production.* Submitted to Environmental Modelling & Software.

The code derives objective weights from DEMATEL expert judgements (the Φ protocol), solves the weighted-sum mixed-integer programmes for concrete block production and supplier selection, and runs the decision-region diagnostic: the four-solve ideal-point certificate, exact decision regions over the weight simplex and the stability margin.

## Requirements

Python 3.12 or later with NumPy, SciPy (HiGHS solvers via `linprog` and `milp`), Matplotlib and openpyxl:

```
pip install -r requirements.txt
```

No special hardware is needed. Run every script from this folder.

## Data

| File | Contents |
|---|---|
| `data/expert_matrices.xlsx` | 15 anonymised 14×14 direct-influence matrices (one sheet per expert, ratings 0–4; factor order as in `dematel_data.py`) |
| `Ksum.npy` | Element-wise sum of the 15 matrices (reproduces Table 2) |
| `goncu.py` | Published D and R values used in the supplier application (Göncü and Çetin, 2022, Table 1, CC BY) |
| `results/` | The outputs reported in the paper |

## Scripts and what they reproduce

| Script | Reproduces |
|---|---|
| `dematel_data.py`, `phi.py` | DEMATEL computation and the Φ protocol with all variants (Tables 1–2) |
| `block.py`, `regions.py` | Block-production model; exact decision regions and stability margins |
| `run_block_regions.py` | Table 6 and Appendix D |
| `run_sensitivity.py` | Table 7, the certificate (Corollary 1) and the water-floor example |
| `panel_real.py` | Figure 3 and Table A.2 (panels resampled from the 15 experts) |
| `second_application.py` | The thesis supplier-selection instance (Section 5.6, Figure E.1) |
| `supplier.py`, `run_supplier_family.py` | Table 8 and Figure 6. Run `panel_real.py` first, then e.g. `python3 run_supplier_family.py base 50 0` (level, number of instances, first seed) |
| `check_bound.py` | Numerical check of Proposition 3 |
| `fig1_procedure.py`, `fig2_prominence_relation.py`, `figs_regions.py`, `figs_panel_supplier.py` | All figures (PDF, PNG and EPS) in `figures/` |

## Figure file names

| Output file | Figure in the paper |
|---|---|
| `fig1_procedure` | Figure 1 |
| `fig2_prominence_relation` | Figure 2 |
| `fig5_panel_size` | Figure 3 |
| `fig3_regions_base` | Figure 4 |
| `fig4_regions_relaxed` | Figure 5 |
| `fig6_supplier_family` | Figure 6 |
| `figS1_bootstrap_hard`, `figS2_bootstrap_soft` | Figures B.1 and B.2 |
| `figS3_regions_profiles`, `figS4_regions_emissions` | Figures D.1 and D.2 |
| `figS5_supplier_instance` | Figure E.1 |

## Random seeds

Bootstrap `default_rng(42)`; panels `default_rng(2026 + K)`; supplier instances 1000–1099 per constraint level; perturbations 11.

## Licence

MIT (see `LICENSE`).

## Contact

Patrick Keith Mwenelupembe, College of Economics and Management, Nanjing University of Aeronautics and Astronautics, China. patrickmwenelupembe99@nuaa.edu.cn
