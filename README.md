# Pure-Physics SS316L Multi-Scale OpenWAAM Simulation & Benchmark Suite

Complete pure-physics codebase, datasets, 600-DPI figures, transient/3D GIF animations, CSV/LaTeX tables, and JSON numerical results for **Wire Arc Additive Manufacturing (WAAM) of $\varnothing 1.2\text{ mm}$ ER316L / SS316L**, built upon [`BaratiLab/openwaam`](https://github.com/BaratiLab/openwaam) (MIT License) without black-box machine learning surrogates.

---

## Repository Contents

```text
OpenWAAM-SS316L-PurePhysics/
├── run_all.py                          # CLI entrypoint for simulations, stats, tables & visuals
├── requirements.txt                    # Python dependencies
├── LICENSE                             # MIT License
├── .gitignore
├── ss316l_openwaam/
│   ├── __init__.py
│   ├── datasets.py                     # N=109 verbatim SS316L WAAM runs (3 DOIs) & screening audit
│   ├── analytical_bead.py              # Mass-conserving parabolic BeadModel & 5-fold / LOOCV
│   ├── cfd_studies.py                  # Fixed-physics 3-grid Roache GCI, ablation, C1-C4 & U1-U3
│   ├── partscale_components.py         # ABB IRB 2600 builds (P1-P5, 1.9 mm voxel)
│   └── plotting.py                     # 600-DPI PNG figure generator & GIF animation builder
└── results/
    ├── figures_600dpi/                 # 20 publication-grade PNG figures (600 DPI)
    ├── animations_gif/                 # 13 transient melt-pool & 3D component GIF animations
    ├── tables_csv/                     # 19 CSV datasets, descriptive statistics & error tables
    ├── tables_latex/                   # Booktabs LaTeX summary tables (all_tables_booktabs.tex)
    └── summary_json/                   # Complete numerical summary (ss316l_openwaam_results.json)
```

---

## Visual Overview

| Study Module | Key 600-DPI Figures | Animations (`.gif`) |
|---|---|---|
| Properties & Dataset Screening (`N=109`) | [`Fig_01`](results/figures_600dpi/Fig_01_SS316L_Properties_Compositions.png), [`Fig_02`](results/figures_600dpi/Fig_02_Literature_Envelope_Mass_Conservation.png), [`Fig_02b`](results/figures_600dpi/Fig_02b_Data_Distributions_Correlations.png) | — |
| Roache 3-Grid GCI & Wetting Calibration | [`Fig_03_GCI_and_Wetting_Calibration.png`](results/figures_600dpi/Fig_03_GCI_and_Wetting_Calibration.png) | [`Animation_01_SS316L_Mesh_GCI_Calibration.gif`](results/animations_gif/Animation_01_SS316L_Mesh_GCI_Calibration.gif) |
| 3D CFD Regimes (`C1–C4`) | [`Fig_04_CFD_Regime_Validation_C1_to_C4.png`](results/figures_600dpi/Fig_04_CFD_Regime_Validation_C1_to_C4.png) (+ `Figure_04_1..4`) | [`Animation_04_1..4`](results/animations_gif/) |
| Mass-Conserving Analytical `BeadModel` (`N=109`) | [`Fig_05_Analytical_BeadModel_Validation_N109.png`](results/figures_600dpi/Fig_05_Analytical_BeadModel_Validation_N109.png) | — |
| Industrial ABB IRB 2600 Builds (`P1–P5`) | [`Fig_06_MultiPart_SS316L_Components.png`](results/figures_600dpi/Fig_06_MultiPart_SS316L_Components.png) (+ `Figure_06_1..5`) | [`Animation_06_1..5`](results/animations_gif/) |
| Validation Benchmarks (`U1–U3`) | [`Fig_07_Unknown_Benchmarks_U1_to_U3.png`](results/figures_600dpi/Fig_07_Unknown_Benchmarks_U1_to_U3.png) (+ `Figure_07_1..3`) | [`Animation_07_1..3`](results/animations_gif/) |

---

## Reproducing Simulations Locally

```bash
pip install -r requirements.txt
pip install git+https://github.com/BaratiLab/openwaam.git
python run_all.py
```

By default, outputs are written to `./results/`. Re-run `python run_all.py --use-cache` after the initial pass to regenerate all PNG figures, GIFs, CSV tables, and JSON summaries from cached solver fields.

---

## Uploading to GitHub

- **GitHub Web UI:** Open your repository -> *Add file -> Upload files* -> drag the contents of `OpenWAAM-SS316L-PurePhysics/` (all files are `< 1.85 MB` each; total `~25 MB`).
- **Git CLI:**
  ```bash
  cd OpenWAAM-SS316L-PurePhysics
  git init
  git add .
  git commit -m "Initial release: SS316L pure-physics OpenWAAM code, plots, GIFs, and results"
  git branch -M main
  git remote add origin https://github.com/<your-username>/OpenWAAM-SS316L-PurePhysics.git
  git push -u origin main
  ```
