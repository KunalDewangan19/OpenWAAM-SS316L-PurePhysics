"""End-to-end execution script for SS316L pure-physics OpenWAAM simulations, 600-DPI figures, GIFs, and tables."""

from __future__ import annotations

import argparse
import json
import os
import pickle
import pathlib
import numpy as np
import pandas as pd
from PIL import Image

from ss316l_openwaam.datasets import (
    get_ss316l_properties_table,
    get_wire_compositions_table,
    get_literature_synthesis_table,
    get_screening_audit_table,
    load_all_datasets,
)
from ss316l_openwaam.analytical_bead import run_analytical_validation
from ss316l_openwaam.cfd_studies import run_all_cfd_studies
from ss316l_openwaam.partscale_components import run_component_studies
from ss316l_openwaam.plotting import generate_all_visuals


def _save_csv(df, path: str) -> None:
    df.to_csv(path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run pure-physics SS316L OpenWAAM benchmark suite.")
    default_out = str(pathlib.Path(__file__).resolve().parent / "results")
    parser.add_argument("--out-dir", default=default_out, help="Output directory for figures, animations, tables, and JSON.")
    parser.add_argument("--use-cache", action="store_true", help="Reuse cached simulation pickle if present.")
    args = parser.parse_args()

    out_dir = os.path.abspath(args.out_dir)
    fig_dir = os.path.join(out_dir, "figures_600dpi")
    anim_dir = os.path.join(out_dir, "animations_gif")
    csv_dir = os.path.join(out_dir, "tables_csv")
    tex_dir = os.path.join(out_dir, "tables_latex")
    res_dir = os.path.join(out_dir, "summary_json")
    for d in (fig_dir, anim_dir, csv_dir, tex_dir, res_dir):
        os.makedirs(d, exist_ok=True)

    # 1. Datasets & Tables
    df_props = get_ss316l_properties_table()
    df_comp = get_wire_compositions_table()
    df_lit = get_literature_synthesis_table()
    df_audit = get_screening_audit_table()
    df_di, df_ch, df_vg = load_all_datasets()

    # Compute descriptive dataset statistics table (Table 2D)
    stat_rows = []
    for cohort, df_c, vars_list in [
        ("Di et al. (2024) [N=85]", df_di, ["WFS (m/min)", "TS (mm/s)", "Current (A)", "Voltage (V)", "Heat Input (J/mm)", "OpenWAAM Bead Area (mm2)", "Exp BW (mm)", "Exp BH (mm)", "Area Recovery phi_A", "Exp Aspect Ratio (W/H)"]),
        ("Chaudhari et al. (2022) [N=15]", df_ch, ["WFS (m/min)", "TS (mm/s)", "Voltage (V)", "OpenWAAM Bead Area (mm2)", "Exp BW (mm)", "Exp BH (mm)", "Area Recovery phi_A", "Exp Aspect Ratio (W/H)"]),
        ("Vaghasia et al. (2025) [N=9]", df_vg, ["Voltage (V)", "GMR (%CO2)", "TS (mm/s)", "Exp BW (mm)", "Exp BH (mm)", "Exp Aspect Ratio (W/H)"]),
    ]:
        for col in vars_list:
            s = df_c[col].astype(float)
            r_bw = float(s.corr(df_c["Exp BW (mm)"].astype(float)))
            r_bh = float(s.corr(df_c["Exp BH (mm)"].astype(float)))
            stat_rows.append({
                "Cohort": cohort, "Variable": col,
                "Mean": round(float(s.mean()), 3), "SD": round(float(s.std()), 3),
                "Min": round(float(s.min()), 3), "Q25": round(float(s.quantile(0.25)), 3),
                "Median": round(float(s.median()), 3), "Q75": round(float(s.quantile(0.75)), 3),
                "Max": round(float(s.max()), 3), "Skew": round(float(s.skew()), 3),
                "Corr BW": round(r_bw, 3), "Corr BH": round(r_bh, 3),
            })
    df_stats = pd.DataFrame(stat_rows)

    # 2. Analytical Mass-Conserving BeadModel Validation + CV
    print("[ANALYTICAL] Running mass-conserving BeadModel validation & LOOCV across N=109 runs...", flush=True)
    ana_res = run_analytical_validation(df_di, df_ch, df_vg)

    # 3. 3D CFD + Part-Scale Components (with per-run checkpoint cache)
    cache_path = os.path.join(out_dir, "simulation_cache.pkl")
    cfd_cache_dir = os.path.join(out_dir, "cfd_cache")
    part_cache_path = os.path.join(out_dir, "part_cache.pkl")
    if args.use_cache and os.path.exists(cache_path):
        print(f"[CACHE] Loading cached CFD & part-scale results from {cache_path}", flush=True)
        with open(cache_path, "rb") as f:
            cached = pickle.load(f)
        cfd_res = cached["cfd_res"]
        part_res = cached["part_res"]
    else:
        cfd_res = run_all_cfd_studies(df_di, cache_dir=cfd_cache_dir, max_workers=5)
        if os.path.exists(part_cache_path):
            with open(part_cache_path, "rb") as f:
                part_res = pickle.load(f)
        else:
            part_res = run_component_studies(voxel_mm=1.9)
            with open(part_cache_path, "wb") as f:
                pickle.dump(part_res, f)
        with open(cache_path, "wb") as f:
            pickle.dump({"cfd_res": cfd_res, "part_res": part_res}, f)

    # 4. Save all CSV & LaTeX tables
    tables = {
        "Table_1A_SS316L_Properties.csv": df_props,
        "Table_1B_SS316L_Wire_Compositions.csv": df_comp,
        "Table_1C_SS316L_Literature_Synthesis.csv": df_lit,
        "Table_1D_SS316L_Dataset_Screening_Audit.csv": df_audit,
        "Table_2A_Di2024_85Runs.csv": df_di,
        "Table_2B_Chaudhari2022_15Runs.csv": df_ch,
        "Table_2C_Vaghasia2025_9Runs.csv": df_vg,
        "Table_2D_Dataset_Statistics.csv": df_stats,
        "Table_3A_Mesh_Calibration_Ablation.csv": cfd_res["df_mesh"],
        "Table_3B_FixedPhysics_Roache_GCI.csv": cfd_res["df_gci"],
        "Table_4_CFD_Regime_Blind_vs_Calibrated.csv": cfd_res["df_cfd"],
        "Table_5A_Di2024_LOOCV_Errors.csv": ana_res["df_err_di"],
        "Table_5B_Chaudhari2022_LOOCV_Errors.csv": ana_res["df_err_ch"],
        "Table_5C_Vaghasia2025_LOOCV_Errors.csv": ana_res["df_err_vg"],
        "Table_5D_Master_BeadModel_CV_Metrics.csv": ana_res["df_summary"],
        "Table_6A_MultiPart_Summary.csv": part_res["df_parts"],
        "Table_6B_MultiPart_Defect_Risk.csv": part_res["df_defects"],
        "Table_6C_MultiPart_Cost_Breakdown.csv": part_res["df_costs"],
        "Table_7_Unknown_Benchmarks_U1_to_U3.csv": cfd_res["df_unknown"],
    }
    for fname, df_t in tables.items():
        _save_csv(df_t, os.path.join(csv_dir, fname))

    latex_blocks = [
        ("Table 1C: Literature Synthesis", df_lit[["Study", "Journal", "DOI", "Process", "Design", "N Runs", "Mass Inputs"]].to_latex(index=False)),
        ("Table 3A: Mesh & Ablation", cfd_res["df_mesh"][["Case", "h (mm)", "Total Cells", "Contact Angle (deg)", "eta", "CFD BW (mm)", "BW Err (%)", "CFD BH (mm)", "BH Err (%)", "Penetration (mm)"]].to_latex(index=False, float_format="%.2f")),
        ("Table 3B: Fixed-Physics GCI", cfd_res["df_gci"].to_latex(index=False, float_format="%.3f")),
        ("Table 4: 3D CFD Blind vs Calibrated", cfd_res["df_cfd"][["Case", "Protocol", "Eff HI (J/mm)", "Exp BW (mm)", "CFD BW (mm)", "BW Err (%)", "Exp BH (mm)", "CFD BH (mm)", "BH Err (%)", "Mean Err (%)"]].to_latex(index=False, float_format="%.2f")),
        ("Table 5D: Analytical BeadModel CV", ana_res["df_summary"].to_latex(index=False, float_format="%.4f")),
        ("Table 6A: Multi-Part Summary", part_res["df_parts"][["Part", "Layers", "Build Time (s)", "Mass (g)", "Peak T (K)", "Max Interpass (K)", "Max Disp (mm)", "Defect Score", "Cost (GBP)"]].to_latex(index=False, float_format="%.2f")),
        ("Table 6B: Defect Risk Indicators", part_res["df_defects"].to_latex(index=False, float_format="%.2f")),
        ("Table 6C: Cost Breakdown", part_res["df_costs"].to_latex(index=False, float_format="%.2f")),
        ("Table 7: Unknown Cases U1-U3", cfd_res["df_unknown"][["Case", "WFS (m/min)", "TS (mm/s)", "I (A)", "V (V)", "Mapped eta", "Mapped ca (deg)", "3D CFD BW (mm)", "BeadModel BW (mm)", "3D CFD BH (mm)", "BeadModel BH (mm)", "CFD Pen (mm)"]].to_latex(index=False, float_format="%.2f")),
    ]
    with open(os.path.join(tex_dir, "all_tables_booktabs.tex"), "w", encoding="utf-8") as f:
        for title, block in latex_blocks:
            f.write(f"% === {title} ===\n{block}\n\n")

    # 5. Generate all 600-DPI figures and GIF animations
    print("[VISUALS] Generating 600-DPI figures and GIF animations...", flush=True)
    generate_all_visuals(
        df_comp, df_di, df_ch, df_vg,
        ana_res, cfd_res, part_res,
        fig_dir, anim_dir,
    )

    # Verify DPI metadata on all generated PNGs
    dpi_report = {}
    for fn in sorted(os.listdir(fig_dir)):
        if fn.endswith(".png"):
            with Image.open(os.path.join(fig_dir, fn)) as im:
                dpi_report[fn] = {"size_px": im.size, "dpi": im.info.get("dpi")}

    # 6. Save comprehensive JSON summary
    summary = {
        "material": "SS316L (exclusively)",
        "total_runs": int(len(df_di) + len(df_ch) + len(df_vg)),
        "dataset_statistics": df_stats.to_dict(orient="records"),
        "mesh_gci": cfd_res["df_gci"].to_dict(orient="records"),
        "mesh_ablation": cfd_res["df_mesh"].to_dict(orient="records"),
        "cfd_c1_c4": cfd_res["df_cfd"].to_dict(orient="records"),
        "analytical_coeffs": ana_res["coeffs"],
        "analytical_summary": ana_res["df_summary"].to_dict(orient="records"),
        "parts_summary": part_res["df_parts"].to_dict(orient="records"),
        "parts_defects": part_res["df_defects"].to_dict(orient="records"),
        "parts_costs": part_res["df_costs"].to_dict(orient="records"),
        "unknown_u1_u3": cfd_res["df_unknown"].to_dict(orient="records"),
        "mapping_coeffs": cfd_res["mapping_coeffs"],
        "figures_600dpi": dpi_report,
        "animations_gif": sorted(os.listdir(anim_dir)),
    }
    with open(os.path.join(res_dir, "ss316l_openwaam_results.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"DONE -> {len(dpi_report)} PNGs (600 DPI) | {len(os.listdir(anim_dir))} GIFs | {len(tables)} CSVs | JSON & LaTeX saved in {out_dir}")


if __name__ == "__main__":
    main()
