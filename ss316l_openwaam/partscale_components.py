"""Part-scale SS316L industrial WAAM component builds on an ABB IRB 2600 robot cell."""

from __future__ import annotations

import time
import numpy as np
import pandas as pd
from openwaam import Process, get_material, defects, cost
from openwaam.partscale import ThermalConfig, ThermalModel, estimate_distortion
from openwaam.robot import BeadModel, Toolpath, get_arm, plan_robot_motion, plan_tcp_trajectory
from openwaam.robot.kinematics import translate
from openwaam.parts import Impeller


def run_component_studies(voxel_mm: float = 1.9) -> dict:
    """Simulate 5 SS316L industrial WAAM builds with resolved thermal, defect, distortion, and cost outputs."""
    print(f"[PART-SCALE 4/4] Running 5 SS316L component simulations at uniform voxel={voxel_mm} mm...", flush=True)
    ss316l = get_material("316L")
    proc_opt = Process(
        current=184.0, voltage=19.6, efficiency=0.62,
        wire_feed_speed=6.0 / 60.0, wire_diameter=0.0012,
        travel_speed=0.008, deposition_efficiency=0.98
    )
    bead_opt = BeadModel(width=7.64e-3, height=3.18e-3)
    lh_wall = bead_opt.layer_height_wall()
    arm_abb = get_arm("abb_irb2600")
    vox = voxel_mm * 1e-3

    path_wall = Toolpath.wall(length=0.080, n_layers=5, layer_height=lh_wall, travel_speed=proc_opt.travel_speed, bead=bead_opt, interpass_dwell=12.0)
    path_cyl  = Toolpath.cylinder(radius=0.028, n_layers=4, layer_height=lh_wall, travel_speed=proc_opt.travel_speed, bead=bead_opt, n_seg=36, interpass_dwell=12.0)
    path_blk  = Toolpath.block(lx=0.044, ly=0.026, n_layers=4, travel_speed=proc_opt.travel_speed, bead=bead_opt, interpass_dwell=12.0)

    theta_n = np.linspace(0, 2 * np.pi, 37)
    nozz_layers = [[np.column_stack([
        (0.018 + 0.014 * (1.0 - (1.0 - min(k * lh_wall / 0.020, 1.0)) ** 1.4)) * np.cos(theta_n),
        (0.018 + 0.014 * (1.0 - (1.0 - min(k * lh_wall / 0.020, 1.0)) ** 1.4)) * np.sin(theta_n)
    ])] for k in range(5)]
    path_nozz = Toolpath.from_contours(nozz_layers, layer_height=lh_wall, travel_speed=proc_opt.travel_speed, bead=bead_opt, interpass_dwell=12.0)

    imp = Impeller(
        radius=0.040, height=0.018, r_nose=0.012, r_bore=0.006, plate=0.003,
        hub_height=0.013, blade_top=0.016, r_inducer=0.024, tip_width=0.005,
        n_blades=4, n_splitters=0, blade_thickness=0.0045
    )
    imp_contours = []
    for lyr in imp.layers(layer_height=lh_wall, step_over=bead_opt.step_over)[:4]:
        clean_c = [
            np.asarray(item[0] if isinstance(item, tuple) else item, dtype=float)[:, :2]
            for item in lyr
            if np.asarray(item[0] if isinstance(item, tuple) else item).ndim == 2
            and len(item[0] if isinstance(item, tuple) else item) >= 2
        ]
        if clean_c:
            imp_contours.append(clean_c)
    path_imp = Toolpath.from_contours(imp_contours, layer_height=lh_wall, travel_speed=proc_opt.travel_speed, bead=bead_opt, interpass_dwell=12.0)

    parts_catalog = [
        ("P1_ThinWall",   "P1: Thin Wall",   "Aerospace / Marine Structural Stiffener", path_wall, "wall"),
        ("P2_Cylinder",   "P2: Cylinder",    "Nuclear / Petrochemical Pressure Vessel", path_cyl,  "wall"),
        ("P3_SolidBlock", "P3: Solid Block", "Offshore Heavy Flange / Tooling Die",     path_blk,  "block"),
        ("P4_BellNozzle", "P4: Bell Nozzle", "Aerospace Propulsion Exhaust Duct",       path_nozz, "wall"),
        ("P5_Impeller",   "P5: Impeller",    "Turbomachinery Centrifugal Compressor",   path_imp,  "isotropic"),
    ]

    part_records = []
    defect_records = []
    cost_records = []
    part_fields = {}

    for ptag, pname, app, ppath, dist_setting in parts_catalog:
        t0 = time.time()
        traj = plan_robot_motion(plan_tcp_trajectory(ppath), arm_abb, part_frame=translate(1.0, 0.0, 0.35))
        tm = ThermalModel(ss316l, proc_opt, traj, bead_opt.width, ppath.layer_height, ThermalConfig(voxel=vox, final_cooling=18.0))
        tm.run(verbose=False)
        tsum = tm.summary()
        dist = estimate_distortion(tm, setting=dist_setting, clamp="bottom", release=True)
        f = tm.fields()
        drep = defects.assess(f, defects.criteria_for("316L"))
        psum = ppath.summary()
        dep_mass = float(tsum["deposited_volume"]) * ss316l.rho
        c_out = cost.build_cost(
            "316L", wire_mass=dep_mass, arc_time=float(psum["arc_time"]),
            build_time=float(tsum["simulated_time"]), arc_energy_kwh=float(tsum["energy_in"]) / 3.6e6
        )
        ip_temps = tsum["interpass_temperature"]
        max_ip = max(ip_temps.values()) if ip_temps else 300.0
        elapsed = time.time() - t0

        part_records.append({
            "Part": pname, "Application": app, "Layers": int(psum["layers"]),
            "Distortion Mode": dist_setting,
            "Weld Len (m)": round(float(psum["weld_length"]), 3),
            "Arc Time (s)": round(float(psum["arc_time"]), 1),
            "Build Time (s)": round(float(tsum["simulated_time"]), 1),
            "Mass (g)": round(dep_mass * 1e3, 1),
            "Peak T (K)": round(float(tsum["peak_temperature"]), 1),
            "Pool W (mm)": round(float(tsum["mean_pool_width"]) * 1e3, 2),
            "Pool D (mm)": round(float(tsum["mean_pool_depth"]) * 1e3, 2),
            "t8/5 Med (s)": round(float(tsum["cooling_time_median"]), 2) if tsum["cooling_time_median"] is not None else np.nan,
            "Max Interpass (K)": round(float(max_ip), 1),
            "Max Disp (mm)": round(float(dist["max_displacement"]) * 1e3, 3),
            "Sub Bow (mm)": round(float(dist["substrate_bow"]) * 1e3, 3),
            "Max VM (MPa)": round(float(dist["max_von_mises"]) / 1e6, 1),
            "Mean VM (MPa)": round(float(dist["mean_von_mises"]) / 1e6, 1),
            "Defect Score": round(float(drep.score), 4) if drep.score is not None else np.nan,
            "Cost (GBP)": round(float(c_out["total"]), 2),
            "Runtime (s)": round(elapsed, 1),
        })

        dtbl = drep.table()
        defect_records.append({
            "Part": pname,
            "LoF Frac (%)": round(100.0 * (dtbl["lack_of_fusion"]["fraction"] or 0.0), 2),
            "LoF Mean": round(dtbl["lack_of_fusion"]["mean"] or 0.0, 4),
            "Vapor Frac (%)": round(100.0 * (dtbl["vaporisation"]["fraction"] or 0.0), 2),
            "Melt Res Frac (%)": round(100.0 * (dtbl["melt_residence"]["fraction"] or 0.0), 2),
            "Melt Res Mean": round(dtbl["melt_residence"]["mean"] or 0.0, 4),
            "Slow Cool Frac (%)": round(100.0 * (dtbl["slow_cooling"]["fraction"] or 0.0), 2),
            "Slow Cool Mean": round(dtbl["slow_cooling"]["mean"] or 0.0, 4),
            "Time Crit Frac (%)": round(100.0 * (dtbl["time_critical"]["fraction"] or 0.0), 2),
            "Composite Score": round(float(drep.score or 0.0), 4),
        })

        cost_records.append({
            "Part": pname, "Mass (g)": round(dep_mass * 1e3, 1),
            "Wire (GBP)": round(float(c_out["wire"]), 3),
            "Gas (GBP)": round(float(c_out["gas"]), 3),
            "Electricity (GBP)": round(float(c_out["electricity"]), 3),
            "Machine (GBP)": round(float(c_out["machine"]), 3),
            "Labour (GBP)": round(float(c_out["labour"]), 3),
            "Setup (GBP)": round(float(c_out["setup"]), 2),
            "Total (GBP)": round(float(c_out["total"]), 2),
            "Unit Cost (GBP/kg)": round(float(c_out["per_kg"]), 1),
        })

        part_fields[ptag] = {
            "pname": pname, "app": app,
            "born": f["born"].copy(),
            "Tp": f["peak_temperature"].copy(),
            "t_act": f["t_act"].copy(),
            "x_mm": f["x"] * 1e3,
            "y_mm": f["y"] * 1e3,
            "z_mm": f["z"] * 1e3,
            "ip_temps": {int(k): float(v) for k, v in ip_temps.items()},
            "rec": part_records[-1],
            "defect": defect_records[-1],
            "cost": cost_records[-1],
            "warnings": list(tm.warnings),
        }
        print(f"  {pname:18s} | PeakT={tsum['peak_temperature']:.1f} K | MaxDisp={dist['max_displacement']*1e3:.3f} mm | DefectScore={drep.score:.4f} | t={elapsed:.1f}s", flush=True)

    return {
        "df_parts": pd.DataFrame(part_records),
        "df_defects": pd.DataFrame(defect_records),
        "df_costs": pd.DataFrame(cost_records),
        "part_fields": part_fields,
    }
