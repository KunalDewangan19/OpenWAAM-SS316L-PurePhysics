"""Verbatim SS316L WAAM experimental datasets, wire chemistries, and OpenWAAM properties."""

from __future__ import annotations

import numpy as np
import pandas as pd
from openwaam import Process, get_material

DI_2024_RAW = [
    (1, 4.0, 3, 135, 15.8, 9.133, 0.292, 4.253, 0.045), (2, 7.0, 6, 203, 19.7, 9.420, 0.253, 3.567, 0.088),
    (3, 3.5, 6, 140, 16.0, 6.793, 0.069, 2.590, 0.083), (4, 8.0, 7, 222, 21.2, 9.643, 0.845, 3.295, 0.080),
    (5, 4.0, 9, 156, 18.2, 6.453, 0.059, 2.730, 0.045), (6, 3.5, 5, 139, 15.8, 7.273, 0.049, 2.680, 0.136),
    (7, 4.5, 3, 159, 17.1, 9.210, 0.151, 4.280, 0.054), (8, 5.0, 14, 165, 18.2, 5.477, 0.541, 1.930, 0.093),
    (9, 8.3, 12, 247, 22.9, 7.520, 0.233, 2.690, 0.037), (10, 7.0, 9, 203, 19.7, 7.193, 0.117, 2.947, 0.040),
    (11, 3.0, 5, 122, 14.6, 6.824, 0.409, 2.853, 0.115), (12, 4.5, 6, 163, 16.8, 7.796, 0.031, 3.050, 0.065),
    (13, 8.3, 11, 247, 23.9, 8.077, 0.268, 2.737, 0.090), (14, 6.0, 8, 184, 19.6, 7.640, 0.320, 3.180, 0.225),
    (15, 5.0, 7, 161, 19.2, 7.453, 0.293, 3.167, 0.203), (16, 4.0, 6, 156, 18.2, 7.470, 0.199, 3.070, 0.229),
    (17, 3.5, 4, 134, 15.4, 7.577, 0.276, 2.870, 0.087), (18, 4.5, 5, 163, 16.8, 8.183, 0.073, 3.118, 0.223),
    (19, 5.0, 8, 166, 19.4, 7.100, 0.216, 3.040, 0.266), (20, 7.0, 10, 206, 19.2, 6.787, 0.115, 2.487, 0.231),
    (21, 4.0, 7, 155, 18.1, 7.060, 0.196, 2.830, 0.109), (22, 8.3, 10, 246, 23.3, 8.620, 0.236, 2.790, 0.062),
    (23, 6.0, 10, 178, 20.8, 6.567, 0.236, 2.320, 0.132), (24, 5.0, 10, 165, 19.7, 6.523, 0.528, 2.640, 0.193),
    (25, 4.0, 4, 156, 18.2, 7.804, 0.046, 3.410, 0.277), (26, 7.0, 12, 206, 19.2, 6.393, 0.120, 2.323, 0.106),
    (27, 4.0, 8, 150, 16.8, 6.640, 0.190, 2.846, 0.110), (28, 4.0, 10, 148, 18.3, 6.227, 0.143, 2.467, 0.196),
    (29, 5.5, 4, 226, 17.6, 8.900, 0.102, 3.960, 0.218), (30, 8.0, 8, 240, 19.0, 9.220, 0.985, 3.187, 0.107),
    (31, 5.0, 12, 155, 20.2, 6.060, 0.091, 2.300, 0.216), (32, 3.0, 7, 121, 14.5, 5.967, 0.256, 2.287, 0.162),
    (33, 7.5, 5, 221, 19.2, 11.123, 0.202, 3.506, 0.247), (34, 3.0, 8, 122, 14.4, 5.740, 0.117, 1.940, 0.102),
    (35, 4.0, 12, 148, 17.8, 5.727, 0.086, 2.053, 0.066), (36, 5.0, 6, 171, 19.0, 8.123, 0.054, 3.290, 0.194),
    (37, 3.0, 10, 123, 15.0, 5.640, 0.071, 1.850, 0.067), (38, 8.0, 9, 214, 23.7, 8.917, 0.293, 3.015, 0.184),
    (39, 7.0, 7, 214, 16.2, 9.243, 0.526, 3.226, 0.051), (40, 5.0, 9, 168, 19.4, 6.777, 0.111, 2.890, 0.263),
    (41, 4.0, 14, 155, 18.1, 5.177, 0.833, 1.870, 0.034), (42, 8.3, 14, 243, 24.5, 6.727, 0.060, 2.440, 0.205),
    (43, 5.5, 6, 181, 18.1, 8.307, 0.090, 3.489, 0.206), (44, 3.5, 7, 145, 16.2, 6.407, 0.052, 2.590, 0.051),
    (45, 6.0, 7, 195, 15.5, 8.457, 0.292, 3.170, 0.121), (46, 8.0, 14, 223, 21.5, 6.407, 0.168, 2.207, 0.188),
    (47, 7.5, 8, 217, 19.9, 7.970, 0.218, 3.260, 0.177), (48, 4.0, 8, 150, 16.8, 6.640, 0.140, 2.980, 0.161),
    (49, 6.0, 8, 184, 19.6, 7.720, 0.305, 3.070, 0.085), (50, 3.0, 5, 128, 14.7, 6.573, 0.090, 2.720, 0.218),
    (51, 7.0, 9, 218, 18.8, 7.260, 0.241, 2.924, 0.062), (52, 8.0, 8, 222, 21.9, 9.300, 0.205, 3.500, 0.199),
    (53, 5.0, 14, 165, 15.2, 5.050, 0.236, 2.010, 0.167), (54, 3.0, 8, 127, 14.6, 5.806, 0.172, 1.927, 0.230),
    (55, 8.3, 14, 243, 24.5, 6.727, 0.048, 2.370, 0.139), (56, 5.0, 9, 168, 19.4, 6.777, 0.040, 2.877, 0.156),
    (57, 4.0, 6, 156, 18.1, 7.400, 0.065, 3.020, 0.136), (58, 5.0, 6, 171, 19.0, 8.010, 0.119, 2.976, 0.073),
    (59, 8.0, 14, 236, 19.0, 6.587, 0.333, 2.260, 0.065), (60, 5.0, 8, 166, 19.4, 7.350, 0.150, 2.860, 0.240),
    (61, 4.0, 4, 155, 18.2, 7.796, 0.068, 3.440, 0.227), (62, 8.3, 10, 246, 23.5, 8.620, 0.111, 2.817, 0.037),
    (63, 4.0, 9, 158, 18.1, 6.370, 0.108, 2.667, 0.222), (64, 5.0, 10, 164, 19.7, 6.260, 0.096, 2.377, 0.078),
    (65, 5.5, 4, 185, 18.1, 8.964, 0.057, 3.943, 0.176), (66, 4.0, 14, 155, 18.2, 5.177, 0.205, 1.667, 0.191),
    (67, 7.0, 9, 203, 20.1, 7.183, 0.055, 2.910, 0.214), (68, 8.3, 11, 245, 24.1, 7.967, 0.095, 2.638, 0.172),
    (69, 7.5, 5, 219, 19.4, 11.123, 0.223, 3.337, 0.230), (70, 5.5, 6, 181, 18.2, 8.307, 0.198, 3.516, 0.250),
    (71, 4.0, 7, 155, 18.1, 6.820, 0.073, 2.790, 0.130), (72, 7.5, 8, 219, 19.4, 7.940, 0.107, 3.250, 0.258),
    (73, 8.3, 12, 245, 24.1, 7.580, 0.271, 2.650, 0.091), (74, 5.0, 8, 167, 19.5, 7.430, 0.297, 2.800, 0.148),
    (75, 5.0, 6, 171, 19.0, 7.860, 0.253, 2.950, 0.102), (76, 6.0, 7, 195, 15.5, 8.195, 0.213, 3.145, 0.107),
    (77, 8.0, 7, 222, 21.2, 9.677, 0.166, 3.237, 0.087), (78, 5.0, 7, 161, 19.2, 7.206, 0.083, 3.005, 0.042),
    (79, 7.0, 7, 214, 16.2, 8.885, 0.115, 3.262, 0.085), (80, 6.0, 10, 178, 20.8, 6.660, 0.061, 2.240, 0.060),
    (81, 7.0, 12, 206, 19.2, 6.280, 0.167, 2.260, 0.024), (82, 7.0, 6, 203, 19.7, 9.180, 0.130, 3.620, 0.195),
    (83, 8.0, 9, 214, 23.7, 9.010, 0.100, 2.976, 0.105), (84, 5.0, 12, 155, 20.2, 6.190, 0.199, 2.260, 0.103),
    (85, 7.0, 10, 206, 19.2, 7.220, 0.103, 2.780, 0.079),
]

CHAUDHARI_2022_RAW = [
    (1, 6, 150, 19, 9.24, 5.82), (2, 4, 125, 20, 6.89, 4.23), (3, 5, 175, 19, 6.23, 4.27),
    (4, 5, 175, 21, 8.68, 5.12), (5, 4, 150, 21, 7.38, 4.11), (6, 5, 150, 20, 7.53, 4.61),
    (7, 6, 125, 20, 9.88, 6.05), (8, 5, 125, 19, 8.28, 5.30), (9, 5, 150, 20, 7.46, 4.55),
    (10, 6, 150, 21, 9.97, 5.89), (11, 6, 175, 20, 9.17, 5.62), (12, 4, 175, 20, 5.90, 3.63),
    (13, 5, 150, 20, 7.41, 4.51), (14, 4, 150, 19, 6.25, 3.99), (15, 5, 125, 21, 8.47, 5.21),
]

VAGHASIA_2025_RAW = [
    (1, 20, 1, 24, 5.63, 7.33), (2, 20, 3, 26, 4.52, 6.75), (3, 20, 5, 28, 3.94, 6.23),
    (4, 22, 1, 26, 4.32, 8.31), (5, 22, 3, 28, 3.91, 7.84), (6, 22, 5, 24, 5.81, 7.72),
    (7, 24, 1, 28, 3.21, 9.46), (8, 24, 3, 24, 4.79, 9.24), (9, 24, 5, 26, 4.06, 8.98),
]


def get_ss316l_properties_table() -> pd.DataFrame:
    """Return OpenWAAM's built-in SS316L thermophysical, fluid, and mechanical parameters."""
    m = get_material("316L")
    alpha_s = m.k_solid / (m.rho * m.cp_solid) * 1e6
    alpha_l = m.k_liquid / (m.rho * m.cp_liquid) * 1e6
    return pd.DataFrame([
        {"Category": "Thermal",    "Property": "Density",                    "Symbol": "rho",      "Value": m.rho,                 "Unit": "kg/m^3"},
        {"Category": "Thermal",    "Property": "Solidus Temperature",        "Symbol": "T_s",      "Value": m.T_solidus,           "Unit": "K"},
        {"Category": "Thermal",    "Property": "Liquidus Temperature",       "Symbol": "T_l",      "Value": m.T_liquidus,          "Unit": "K"},
        {"Category": "Thermal",    "Property": "Mushy Zone Range",           "Symbol": "Delta T",  "Value": m.T_liquidus - m.T_solidus, "Unit": "K"},
        {"Category": "Thermal",    "Property": "Boiling Temperature",        "Symbol": "T_b",      "Value": m.T_boil,              "Unit": "K"},
        {"Category": "Thermal",    "Property": "Solid Thermal Conductivity", "Symbol": "k_s",      "Value": m.k_solid,             "Unit": "W/(m K)"},
        {"Category": "Thermal",    "Property": "Liquid Thermal Conductivity","Symbol": "k_l",      "Value": m.k_liquid,            "Unit": "W/(m K)"},
        {"Category": "Thermal",    "Property": "Solid Specific Heat",        "Symbol": "cp_s",     "Value": m.cp_solid,            "Unit": "J/(kg K)"},
        {"Category": "Thermal",    "Property": "Liquid Specific Heat",       "Symbol": "cp_l",     "Value": m.cp_liquid,           "Unit": "J/(kg K)"},
        {"Category": "Thermal",    "Property": "Solid Thermal Diffusivity",  "Symbol": "alpha_s",  "Value": round(alpha_s, 3),     "Unit": "mm^2/s"},
        {"Category": "Thermal",    "Property": "Liquid Thermal Diffusivity", "Symbol": "alpha_l",  "Value": round(alpha_l, 3),     "Unit": "mm^2/s"},
        {"Category": "Thermal",    "Property": "Latent Heat of Fusion",      "Symbol": "L_f",      "Value": m.latent_fusion / 1e3, "Unit": "kJ/kg"},
        {"Category": "Thermal",    "Property": "Latent Heat of Vaporization","Symbol": "L_v",      "Value": m.latent_vapor / 1e3,  "Unit": "kJ/kg"},
        {"Category": "Thermal",    "Property": "Surface Emissivity",         "Symbol": "eps",      "Value": m.emissivity,          "Unit": "-"},
        {"Category": "Fluid/CFD",  "Property": "Dynamic Viscosity",          "Symbol": "mu_m",     "Value": m.viscosity * 1e3,     "Unit": "mPa s"},
        {"Category": "Fluid/CFD",  "Property": "Surface Tension",            "Symbol": "sigma_0",  "Value": m.surface_tension,     "Unit": "N/m"},
        {"Category": "Fluid/CFD",  "Property": "Marangoni Coefficient",      "Symbol": "dsigma/dT","Value": m.dsigma_dT * 1e3,     "Unit": "mN/(m K)"},
        {"Category": "Fluid/CFD",  "Property": "Liquid Volumetric Expansion","Symbol": "beta_T",   "Value": m.expansion * 1e4,     "Unit": "10^-4 /K"},
        {"Category": "Fluid/CFD",  "Property": "Molar Mass",                 "Symbol": "M_m",      "Value": m.molar_mass * 1e3,    "Unit": "g/mol"},
        {"Category": "Mechanical", "Property": "Young's Modulus",            "Symbol": "E",        "Value": m.youngs / 1e9,        "Unit": "GPa"},
        {"Category": "Mechanical", "Property": "Poisson's Ratio",            "Symbol": "nu",       "Value": m.poisson,             "Unit": "-"},
        {"Category": "Mechanical", "Property": "Linear Thermal Expansion",   "Symbol": "alpha_CTE","Value": m.cte * 1e6,           "Unit": "10^-6 /K"},
        {"Category": "Mechanical", "Property": "Yield Strength",             "Symbol": "sigma_y",  "Value": m.yield_stress / 1e6,  "Unit": "MPa"},
    ])


def get_wire_compositions_table() -> pd.DataFrame:
    """Published ER316L/SS316L filler-wire compositions across the 3 benchmark studies (wt.%)."""
    return pd.DataFrame([
        {"Study": "Di et al. (2024)",       "DOI": "10.3390/mi15050615",       "Wire (mm)": 1.2, "Cr": 18.39, "Ni": 12.50, "Mo": 2.25, "Mn": 1.69, "Si": 0.81, "C": 0.020, "S": 0.015, "P": 0.015, "N": 0.013, "Fe": "Bal."},
        {"Study": "Chaudhari et al. (2022)","DOI": "10.3390/met12071232",      "Wire (mm)": 1.2, "Cr": 17.09, "Ni": 10.61, "Mo": 2.38, "Mn": 1.17, "Si": 0.59, "C": 0.013, "S": 0.011, "P": 0.011, "N": 0.090, "Fe": "Bal."},
        {"Study": "Vaghasia et al. (2025)", "DOI": "10.3390/engproc2025114013","Wire (mm)": 1.2, "Cr": 17.09, "Ni": 10.61, "Mo": 2.38, "Mn": 1.17, "Si": 0.59, "C": 0.013, "S": 0.011, "P": 0.011, "N": 0.090, "Fe": "Bal."},
    ])


def get_literature_synthesis_table() -> pd.DataFrame:
    """Master literature synthesis across the 3 included 1.2 mm SS316L-on-SS316L WAAM studies (N = 109)."""
    return pd.DataFrame([
        {"Study": "Di et al. (2024)",       "Journal": "Micromachines 15(5):615", "DOI": "10.3390/mi15050615",       "Process": "CMT-WAAM (Fronius CMT 4000)",    "Shielding Gas": "80% Ar / 20% CO2 (20 L/min)", "Design": "Full Parametric Matrix", "N Runs": 85, "Inputs": "WFS, TS, I, V",     "Outputs": "BW, BH (mean & SD)", "Mass Inputs": "Complete"},
        {"Study": "Chaudhari et al. (2022)","Journal": "Metals 12(7):1232",       "DOI": "10.3390/met12071232",      "Process": "GMAW-WAAM (Kemppi Pro MIG-530)", "Shielding Gas": "98% Ar / 2% O2 (15 L/min)",   "Design": "Box-Behnken (BBD)",      "N Runs": 15, "Inputs": "WFS, TS, V",        "Outputs": "BW, BH",             "Mass Inputs": "Complete (synergic I)"},
        {"Study": "Vaghasia et al. (2025)", "Journal": "Eng. Proc. 114(1):13",    "DOI": "10.3390/engproc2025114013","Process": "GMAW-WAAM",                      "Shielding Gas": "95-99% Ar / 1-5% CO2 (GMR)",  "Design": "Taguchi L9 OA",          "N Runs": 9,  "Inputs": "V, GMR (%CO2), TS", "Outputs": "BW, BH",             "Mass Inputs": "Reduced (WFS, I omitted)"},
    ])


def get_screening_audit_table() -> pd.DataFrame:
    """Transparent alloy-scope and physical completeness audit (no outcome/R2-based filtering)."""
    return pd.DataFrame([
        {"Study": "Di et al. (2024)",       "DOI": "10.3390/mi15050615",       "Alloy & Wire": "ER316L (1.2 mm) on SS316L", "N": 85, "Status": "Included (Primary + CFD)",       "Objective Basis": "Complete WFS, TS, I, V, BW, BH (mean/SD); fill ~ 0.65 matches parabolic mass conservation."},
        {"Study": "Chaudhari et al. (2022)","DOI": "10.3390/met12071232",      "Alloy & Wire": "ER316L (1.2 mm) on SS316L", "N": 15, "Status": "Included (Mass-Conserving Cohort)","Objective Basis": "Complete WFS, TS, V, BW, BH; low-TS GMAW regime (2.08-2.92 mm/s) testing dilution boundary."},
        {"Study": "Vaghasia et al. (2025)", "DOI": "10.3390/engproc2025114013","Alloy & Wire": "SS316L (1.2 mm) on SS316L", "N": 9,  "Status": "Included (Separate Taguchi Cohort)","Objective Basis": "SS316L Taguchi L9; WFS and I unreported, so evaluated separately without pooling into A_fed."},
        {"Study": "Patel et al. (2025)",    "DOI": "10.3390/engproc2025114014","Alloy & Wire": "80B2 cored wire on mild steel","N": 15,"Status": "Excluded (Out of Alloy Scope)",   "Objective Basis": "Low-alloy 80B2 steel wire rather than SS316L/ER316L."},
        {"Study": "Pereira et al. (2024)",  "DOI": "10.3390/ma17225422",       "Alloy & Wire": "ER316LSi (1.0 mm) on S275JR","N": 7, "Status": "Excluded (Wire/Substrate Mismatch)","Objective Basis": "1.0 mm wire on bimetallic S275JR mild steel; V and I not tabulated."},
        {"Study": "Subadra et al. (2024)",  "DOI": "10.1007/s40194-024-01855-w","Alloy & Wire": "316L (1.0 mm) MIG",        "N": 58, "Status": "Excluded (Wire Diameter Mismatch)","Objective Basis": "1.0 mm wire diameter (distinct melting/droplet scale from 1.2 mm ER316L cohort)."},
        {"Study": "Wang et al. (2024)",     "DOI": "10.5937/fme2404563W",      "Alloy & Wire": "ER316L (1.2 mm) on Q235",   "N": 18, "Status": "Excluded (Substrate Mismatch)",   "Objective Basis": "Deposited on Q235 carbon steel substrate rather than homogeneous SS316L substrate."},
    ])


def load_all_datasets() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build DataFrames for all 109 verbatim SS316L runs with OpenWAAM Process quantities."""
    df_di = pd.DataFrame(DI_2024_RAW, columns=[
        "Run", "WFS (m/min)", "TS (mm/s)", "Current (A)", "Voltage (V)",
        "Exp BW (mm)", "BW SD (mm)", "Exp BH (mm)", "BH SD (mm)"
    ])
    areas, pwr, hi, ratio = [], [], [], []
    for _, r in df_di.iterrows():
        p = Process(
            current=r["Current (A)"], voltage=r["Voltage (V)"], efficiency=0.70,
            wire_feed_speed=r["WFS (m/min)"] / 60.0, wire_diameter=0.0012,
            travel_speed=r["TS (mm/s)"] * 1e-3, deposition_efficiency=0.98
        )
        areas.append(p.bead_area * 1e6)
        pwr.append(p.gross_power)
        hi.append(p.heat_input * 1e-3)
        ratio.append((r["WFS (m/min)"] * 1000.0 / 60.0) / r["TS (mm/s)"])
    df_di["Arc Power (W)"] = pwr
    df_di["Heat Input (J/mm)"] = hi
    df_di["WFS/TS Ratio"] = ratio
    df_di["OpenWAAM Bead Area (mm2)"] = areas
    df_di["Exp Parabolic Area (mm2)"] = (2.0 / 3.0) * df_di["Exp BW (mm)"] * df_di["Exp BH (mm)"]
    df_di["Area Recovery phi_A"] = df_di["Exp Parabolic Area (mm2)"] / df_di["OpenWAAM Bead Area (mm2)"]
    df_di["Exp Aspect Ratio (W/H)"] = df_di["Exp BW (mm)"] / df_di["Exp BH (mm)"]

    df_ch = pd.DataFrame(CHAUDHARI_2022_RAW, columns=[
        "Run", "WFS (m/min)", "TS (mm/min)", "Voltage (V)", "Exp BW (mm)", "Exp BH (mm)"
    ])
    df_ch["TS (mm/s)"] = df_ch["TS (mm/min)"] / 60.0
    df_ch["WFS/TS Ratio"] = (df_ch["WFS (m/min)"] * 1000.0 / 60.0) / df_ch["TS (mm/s)"]
    # Note: Chaudhari et al. (2022) did not report current separately; Process.bead_area depends only on WFS, d_w, eta_d, TS.
    df_ch["OpenWAAM Bead Area (mm2)"] = [
        Process(
            current=160.0, voltage=r["Voltage (V)"], efficiency=0.80,
            wire_feed_speed=r["WFS (m/min)"] / 60.0, wire_diameter=0.0012,
            travel_speed=r["TS (mm/s)"] * 1e-3, deposition_efficiency=0.98
        ).bead_area * 1e6
        for _, r in df_ch.iterrows()
    ]
    df_ch["Exp Parabolic Area (mm2)"] = (2.0 / 3.0) * df_ch["Exp BW (mm)"] * df_ch["Exp BH (mm)"]
    df_ch["Area Recovery phi_A"] = df_ch["Exp Parabolic Area (mm2)"] / df_ch["OpenWAAM Bead Area (mm2)"]
    df_ch["Exp Aspect Ratio (W/H)"] = df_ch["Exp BW (mm)"] / df_ch["Exp BH (mm)"]

    df_vg = pd.DataFrame(VAGHASIA_2025_RAW, columns=[
        "Run", "Voltage (V)", "GMR (%CO2)", "TS (mm/s)", "Exp BH (mm)", "Exp BW (mm)"
    ])
    df_vg["V/TS Ratio"] = df_vg["Voltage (V)"] / df_vg["TS (mm/s)"]
    df_vg["Exp Aspect Ratio (W/H)"] = df_vg["Exp BW (mm)"] / df_vg["Exp BH (mm)"]
    return df_di, df_ch, df_vg
