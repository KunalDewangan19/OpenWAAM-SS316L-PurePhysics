"""3D OpenWAAM MeltPoolSim studies: Roache GCI, calibration ablation, C1-C4 transfer, and U1-U3 blind benchmarks."""

from __future__ import annotations

import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from .analytical_bead import fit_mass_conserving_wetting, predict_mass_conserving_wetting


def _init_worker() -> None:
    """Pin each worker process to 2 Numba threads to prevent CG barrier contention."""
    os.environ["NUMBA_NUM_THREADS"] = "2"


def _solve_celik_order(f3: float, f2: float, f1: float, r32: float, r21: float) -> tuple[float | None, str]:
    """Solve Celik et al. (2008) fixed-point equation for observed order of accuracy p."""
    e32 = f3 - f2
    e21 = f2 - f1
    if abs(e21) < 1e-12:
        return None, "Converged (zero diff)"
    ratio = e32 / e21
    s = 1.0 if ratio > 0.0 else -1.0
    if s < 0:
        return None, f"Oscillatory (|e21/e32|={abs(e21/max(abs(e32), 1e-12)):.2f})"
    p = 1.5
    for _ in range(100):
        num = r21 ** p - s
        den = r32 ** p - s
        if num <= 0 or den <= 0:
            return None, "Non-asymptotic"
        q = np.log(num / den)
        p_new = abs(np.log(abs(ratio)) + q) / np.log(r21)
        if abs(p_new - p) < 1e-8:
            return float(np.clip(p_new, 0.2, 6.0)), "Monotonic"
        p = 0.5 * (p + p_new)
    return float(np.clip(p, 0.2, 6.0)), "Monotonic (approx)"


def run_single_cfd(
    I: float,
    V: float,
    WFS_m_min: float,
    TS_mm_s: float,
    h_mm: float,
    ca: float,
    eta: float,
    sq_mm: float,
    t_end: float,
    n_snaps: int = 8,
    lx: float = 0.022,
    ly: float = 0.0070,
    lz: float = 0.0105,
    cache_file: str | None = None,
) -> dict:
    """Execute one 3D symmetry-plane OpenWAAM MeltPoolSim case in a single continuous run."""
    if cache_file and os.path.exists(cache_file):
        with open(cache_file, "rb") as f:
            return pickle.load(f)

    os.environ.setdefault("NUMBA_NUM_THREADS", "2")
    from openwaam import Process, get_material
    from openwaam.meltpool import MeltPoolConfig, MeltPoolSim

    ss316l = get_material("316L")
    t0 = time.time()
    hh = h_mm * 1e-3
    snap_round = lambda v: round(v / hh) * hh
    proc = Process(
        current=I, voltage=V, efficiency=eta,
        wire_feed_speed=WFS_m_min / 60.0, wire_diameter=0.0012,
        travel_speed=TS_mm_s * 1e-3, deposition_efficiency=0.98
    )
    cfg = MeltPoolConfig(
        h=hh, lx=snap_round(lx), ly=snap_round(ly), lz=snap_round(lz),
        substrate_thickness=snap_round(0.0040), torch_x0=0.0045,
        two_d=False, symmetry_y=True, wetting="neutral",
        contact_angle=ca, sigma_q=sq_mm * 1e-3, sigma_p=sq_mm * 1e-3
    )
    sim = MeltPoolSim(ss316l, proc, cfg)
    snaps = []

    def _cb(s):
        if s.t >= t_end / (n_snaps * 2.0):
            snaps.append((
                float(s.t),
                s.interior(s.T)[:, 0, :].copy(),
                s.interior(s.alpha)[:, 0, :].copy(),
                float(s.torch_position()[0] * 1e3),
            ))

    sim.run(t_end, verbose=False, callback=_cb, callback_dt=t_end / n_snaps)
    if not snaps or abs(snaps[-1][0] - sim.t) > 1e-4:
        snaps.append((
            float(sim.t),
            sim.interior(sim.T)[:, 0, :].copy(),
            sim.interior(sim.alpha)[:, 0, :].copy(),
            float(sim.torch_position()[0] * 1e3),
        ))
    snaps = snaps[-n_snaps:]
    elapsed = time.time() - t0
    bm = sim.bead_metrics()
    pdim = sim.pool_dimensions()
    T_full = sim.interior(sim.T)
    a_full = sim.interior(sim.alpha)
    tx_end = float(sim.torch_position()[0])
    mid_i = min(sim.nx - 2, max(2, int((0.0045 + 0.5 * (tx_end - 0.0045)) / hh)))

    out = {
        "nx": int(sim.nx), "ny": int(sim.ny), "nz": int(sim.nz),
        "cells": int(sim.nx * sim.ny * sim.nz),
        "h_mm": float(h_mm),
        "ks": int(sim.k_substrate),
        "bw_mm": float(bm["width"] * 1e3),
        "bh_mm": float(bm["height"] * 1e3),
        "pen_mm": float(bm["penetration"] * 1e3),
        "area_mm2": float(bm["area"] * 1e6),
        "tmax_K": float(T_full.max()),
        "pool_L_mm": float(pdim.get("length", 0.0) * 1e3),
        "pool_W_mm": float(pdim.get("width", 0.0) * 1e3),
        "pool_D_mm": float(pdim.get("depth", 0.0) * 1e3),
        "recycled_pct": float(100.0 * sim.volume_recycled / max(sim.volume_fed, 1e-12)),
        "tx_mm": float(tx_end * 1e3),
        "mid_i": int(mid_i),
        "T_xz": T_full[:, 0, :].copy(),
        "a_xz": a_full[:, 0, :].copy(),
        "T_yz_half": T_full[mid_i, :, :].copy(),
        "a_yz_half": a_full[mid_i, :, :].copy(),
        "snaps": snaps,
        "runtime_s": float(elapsed),
    }
    if cache_file:
        os.makedirs(os.path.dirname(cache_file), exist_ok=True)
        with open(cache_file, "wb") as f:
            pickle.dump(out, f)
    return out


def _run_job(job: tuple[str, dict]) -> tuple[str, dict]:
    key, kw = job
    return key, run_single_cfd(**kw)


def run_all_cfd_studies(df_di: pd.DataFrame, cache_dir: str | None = None, max_workers: int = 5) -> dict:
    """Run GCI, calibration ablation, C1-C4 blind vs. calibrated transfer, and U1-U3 benchmarks."""
    from openwaam import Process

    EXP_BW_REF, EXP_BH_REF = 7.640, 3.180

    gci_meshes = [
        {"Tag": "U0: Medium Uncal (h=0.50mm)", "h_mm": 0.50, "ca": 90.0,  "sq_mm": 2.5, "eta": 0.70},
        {"Tag": "G3: Coarse Calib (h=0.65mm)", "h_mm": 0.65, "ca": 122.0, "sq_mm": 2.0, "eta": 0.62},
        {"Tag": "G2: Medium Calib (h=0.50mm)", "h_mm": 0.50, "ca": 122.0, "sq_mm": 2.0, "eta": 0.62},
        {"Tag": "G1: Fine Calib   (h=0.38mm)", "h_mm": 0.38, "ca": 122.0, "sq_mm": 2.0, "eta": 0.62},
    ]

    cfd_cases = [
        {"Tag": "C1_LowHI",   "Case": "C1 (Low HI, Fine Bead)",      "Run": 34, "WFS": 3.0, "TS": 8.0,  "I": 122.0, "V": 14.4, "Exp_BW": 5.740, "Exp_BH": 1.940, "t_end": 1.25, "ca": 110.0, "eta": 0.78, "sq_mm": 2.2},
        {"Tag": "C2_Optimal", "Case": "C2 (Optimal HI, Balanced)",   "Run": 14, "WFS": 6.0, "TS": 8.0,  "I": 184.0, "V": 19.6, "Exp_BW": 7.640, "Exp_BH": 3.180, "t_end": 1.15, "ca": 122.0, "eta": 0.62, "sq_mm": 2.0},
        {"Tag": "C3_HighSpd", "Case": "C3 (High Speed, High Power)", "Run": 42, "WFS": 8.3, "TS": 14.0, "I": 243.0, "V": 24.5, "Exp_BW": 6.727, "Exp_BH": 2.440, "t_end": 1.00, "ca": 98.0,  "eta": 0.50, "sq_mm": 1.65},
        {"Tag": "C4_HighHI",  "Case": "C4 (High HI, Heavy Deposit)", "Run": 30, "WFS": 8.0, "TS": 8.0,  "I": 240.0, "V": 19.0, "Exp_BW": 9.220, "Exp_BH": 3.187, "t_end": 1.15, "ca": 114.0, "eta": 0.60, "sq_mm": 1.9},
    ]

    # Deterministic (I, TS) mapping fitted strictly on C1-C4
    C_pts = np.array([[1.0, c["I"], c["TS"]] for c in cfd_cases])
    b_eta, *_ = np.linalg.lstsq(C_pts, np.array([c["eta"] for c in cfd_cases]), rcond=None)
    b_ca, *_  = np.linalg.lstsq(C_pts, np.array([c["ca"] for c in cfd_cases]), rcond=None)
    b_sq, *_  = np.linalg.lstsq(C_pts, np.array([c["sq_mm"] for c in cfd_cases]), rcond=None)

    unknown_defs = [
        {"Tag": "U1_Precision_LowHI", "Case": "U1 (Precision Thin-Wall, Low HI)", "WFS": 4.2, "TS": 9.5, "I": 148.0, "V": 17.2, "t_end": 1.05, "Target_App": "Thin-Wall Aerospace / Biomedical Rib"},
        {"Tag": "U2_Balanced_MidWin", "Case": "U2 (Balanced Structural, Mid HI)", "WFS": 6.5, "TS": 9.0, "I": 198.0, "V": 20.4, "t_end": 1.05, "Target_App": "Pressure Vessel / Piping Wall"},
        {"Tag": "U3_Heavy_HighProd",  "Case": "U3 (Heavy Deposition, High HI)",   "WFS": 7.2, "TS": 7.5, "I": 215.0, "V": 20.5, "t_end": 1.25, "Target_App": "Offshore Heavy Flange / Die"},
    ]
    existing_pairs = set(zip(np.round(df_di["WFS (m/min)"], 2), np.round(df_di["TS (mm/s)"], 2)))
    for uc in unknown_defs:
        assert (round(uc["WFS"], 2), round(uc["TS"], 2)) not in existing_pairs

    def _cf(name: str) -> str | None:
        return os.path.join(cache_dir, f"{name}.pkl") if cache_dir else None

    # Assemble all 13 independent CFD jobs and run in parallel workers (2 Numba threads each)
    jobs: list[tuple[str, dict]] = []
    for i, mc in enumerate(gci_meshes):
        jobs.append((f"mesh::{mc['Tag']}", dict(
            I=184.0, V=19.6, WFS_m_min=6.0, TS_mm_s=8.0,
            h_mm=mc["h_mm"], ca=mc["ca"], eta=mc["eta"], sq_mm=mc["sq_mm"],
            t_end=1.15, n_snaps=6, cache_file=_cf(f"mesh_{i}")
        )))
    for c in cfd_cases:
        if c["Tag"] == "C2_Optimal":
            continue
        jobs.append((f"cal::{c['Tag']}", dict(
            I=c["I"], V=c["V"], WFS_m_min=c["WFS"], TS_mm_s=c["TS"],
            h_mm=0.50, ca=c["ca"], eta=c["eta"], sq_mm=c["sq_mm"],
            t_end=c["t_end"], n_snaps=8, cache_file=_cf(f"cal_{c['Tag']}")
        )))
        jobs.append((f"blind::{c['Tag']}", dict(
            I=c["I"], V=c["V"], WFS_m_min=c["WFS"], TS_mm_s=c["TS"],
            h_mm=0.50, ca=122.0, eta=0.62, sq_mm=2.0,
            t_end=c["t_end"], n_snaps=8, cache_file=_cf(f"blind_{c['Tag']}")
        )))
    u_mapped = {}
    for uc in unknown_defs:
        xv = np.array([1.0, uc["I"], uc["TS"]])
        eta_m = float(np.clip(xv @ b_eta, 0.45, 0.85))
        ca_m  = float(np.clip(xv @ b_ca, 90.0, 130.0))
        sq_m  = float(np.clip(xv @ b_sq, 1.50, 2.50))
        u_mapped[uc["Tag"]] = (eta_m, ca_m, sq_m)
        jobs.append((f"unk::{uc['Tag']}", dict(
            I=uc["I"], V=uc["V"], WFS_m_min=uc["WFS"], TS_mm_s=uc["TS"],
            h_mm=0.50, ca=ca_m, eta=eta_m, sq_mm=sq_m,
            t_end=uc["t_end"], n_snaps=8, cache_file=_cf(f"unk_{uc['Tag']}")
        )))

    print(f"[CFD] Launching {len(jobs)} independent 3D VOF-CFD simulations across {max_workers} parallel workers (2 threads/worker)...", flush=True)
    raw_out: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=max_workers, initializer=_init_worker) as pool:
        futs = {pool.submit(_run_job, jb): jb[0] for jb in jobs}
        for fut in as_completed(futs):
            k, res = fut.result()
            raw_out[k] = res
            print(f"  [DONE] {k:36s} | BW={res['bw_mm']:.3f} mm | BH={res['bh_mm']:.3f} mm | Pen={res['pen_mm']:.3f} mm | t={res['runtime_s']:.1f}s", flush=True)

    # Assemble Part A: GCI + Ablation
    mesh_rows, mesh_fields, mesh_snaps = [], {}, {}
    for mc in gci_meshes:
        res = raw_out[f"mesh::{mc['Tag']}"]
        bw_err = 100.0 * abs(res["bw_mm"] - EXP_BW_REF) / EXP_BW_REF
        bh_err = 100.0 * abs(res["bh_mm"] - EXP_BH_REF) / EXP_BH_REF
        mesh_rows.append({
            "Case": mc["Tag"], "h (mm)": mc["h_mm"],
            "Grid": f"{res['nx']}x{res['ny']}x{res['nz']}", "Total Cells": res["cells"],
            "Contact Angle (deg)": mc["ca"], "sigma_q (mm)": mc["sq_mm"], "eta": mc["eta"],
            "Exp BW (mm)": EXP_BW_REF, "CFD BW (mm)": round(res["bw_mm"], 3), "BW Err (%)": round(bw_err, 2),
            "Exp BH (mm)": EXP_BH_REF, "CFD BH (mm)": round(res["bh_mm"], 3), "BH Err (%)": round(bh_err, 2),
            "Mean Err (%)": round(0.5 * (bw_err + bh_err), 2),
            "Penetration (mm)": round(res["pen_mm"], 3),
            "Recycled (%)": round(res["recycled_pct"], 1),
            "T_max (K)": round(res["tmax_K"], 1), "Runtime (s)": round(res["runtime_s"], 1),
        })
        mesh_fields[mc["Tag"]] = res
        mesh_snaps[mc["Tag"]] = (res["snaps"], mc["h_mm"])
    df_mesh = pd.DataFrame(mesh_rows)

    r32, r21, Fs = 0.65 / 0.50, 0.50 / 0.38, 1.25
    gci_rows = []
    for qname, key in [("Bead Width (BW)", "bw_mm"), ("Bead Height (BH)", "bh_mm")]:
        f3 = mesh_fields[gci_meshes[1]["Tag"]][key]
        f2 = mesh_fields[gci_meshes[2]["Tag"]][key]
        f1 = mesh_fields[gci_meshes[3]["Tag"]][key]
        p_obs, conv_mode = _solve_celik_order(f3, f2, f1, r32, r21)
        p_use = p_obs if (p_obs is not None and 0.5 <= p_obs <= 4.0) else 2.0
        eps32 = abs(f3 - f2) / max(abs(f2), 1e-12)
        eps21 = abs(f2 - f1) / max(abs(f1), 1e-12)
        gci32 = Fs * eps32 / (r32 ** p_use - 1.0) * 100.0
        gci21 = Fs * eps21 / (r21 ** p_use - 1.0) * 100.0
        f_ext21 = (r21 ** p_use * f1 - f2) / (r21 ** p_use - 1.0)
        asymp_ratio = round(gci32 / ((r21 ** p_use) * gci21), 3) if gci21 > 1e-9 else None
        gci_rows.append({
            "Quantity": qname, "f3 (0.65mm)": round(f3, 3), "f2 (0.50mm)": round(f2, 3), "f1 (0.38mm)": round(f1, 3),
            "r32": round(r32, 3), "r21": round(r21, 3), "Mode": conv_mode, "p_used": round(p_use, 2),
            "f_ext21": round(f_ext21, 3), "GCI_32 (%)": round(gci32, 2), "GCI_21 (%)": round(gci21, 2),
            "Asymp Ratio": asymp_ratio,
        })
    df_gci = pd.DataFrame(gci_rows)

    # Assemble Part B: C1-C4 Blind vs Regime-Calibrated
    cfd_rows, cfd_results = [], {}
    for c in cfd_cases:
        if c["Tag"] == "C2_Optimal":
            res_cal = mesh_fields["G2: Medium Calib (h=0.50mm)"]
            res_blind = res_cal
        else:
            res_cal = raw_out[f"cal::{c['Tag']}"]
            res_blind = raw_out[f"blind::{c['Tag']}"]
        for proto, r_obj, eta_u, ca_u, sq_u in [
            ("Blind Fixed-C2", res_blind, 0.62, 122.0, 2.0),
            ("Regime-Calibrated", res_cal, c["eta"], c["ca"], c["sq_mm"]),
        ]:
            proto_lbl = "Calibration Anchor (C2)" if (c["Tag"] == "C2_Optimal" and proto == "Blind Fixed-C2") else proto
            bw_e = 100.0 * abs(r_obj["bw_mm"] - c["Exp_BW"]) / c["Exp_BW"]
            bh_e = 100.0 * abs(r_obj["bh_mm"] - c["Exp_BH"]) / c["Exp_BH"]
            hi_eff = eta_u * c["I"] * c["V"] / c["TS"]
            cfd_rows.append({
                "Case": c["Case"], "Protocol": proto_lbl, "Di Run": c["Run"],
                "WFS (m/min)": c["WFS"], "TS (mm/s)": c["TS"], "I (A)": c["I"], "V (V)": c["V"],
                "eta": eta_u, "Contact Angle (deg)": ca_u, "sigma_q (mm)": sq_u,
                "Eff HI (J/mm)": round(hi_eff, 1),
                "Exp BW (mm)": c["Exp_BW"], "CFD BW (mm)": round(r_obj["bw_mm"], 3), "BW Err (%)": round(bw_e, 2),
                "Exp BH (mm)": c["Exp_BH"], "CFD BH (mm)": round(r_obj["bh_mm"], 3), "BH Err (%)": round(bh_e, 2),
                "Mean Err (%)": round(0.5 * (bw_e + bh_e), 2), "Pen (mm)": round(r_obj["pen_mm"], 3),
                "T_max (K)": round(r_obj["tmax_K"], 1), "Pool L (mm)": round(r_obj["pool_L_mm"], 2),
                "Pool W (mm)": round(r_obj["pool_W_mm"], 2), "Runtime (s)": round(r_obj["runtime_s"], 1),
            })
        cfd_results[c["Tag"]] = {"meta": c, "calib": res_cal, "blind": res_blind}
    df_cfd = pd.DataFrame(cfd_rows)

    # Assemble Part C: U1-U3
    A_di = df_di["OpenWAAM Bead Area (mm2)"].to_numpy()
    V_di = df_di["Voltage (V)"].to_numpy()
    TS_di = df_di["TS (mm/s)"].to_numpy()
    c_ar_di, c_phi_di = fit_mass_conserving_wetting(
        A_di, V_di, TS_di, df_di["Exp BW (mm)"].to_numpy(), df_di["Exp BH (mm)"].to_numpy()
    )
    gci_bw_pct = float(df_gci.loc[df_gci["Quantity"] == "Bead Width (BW)", "GCI_21 (%)"].iloc[0])
    gci_bh_pct = float(df_gci.loc[df_gci["Quantity"] == "Bead Height (BH)", "GCI_21 (%)"].iloc[0])

    unk_rows, unk_results = [], {}
    for uc in unknown_defs:
        eta_m, ca_m, sq_m = u_mapped[uc["Tag"]]
        res_u = raw_out[f"unk::{uc['Tag']}"]
        proc_u = Process(
            current=uc["I"], voltage=uc["V"], efficiency=eta_m,
            wire_feed_speed=uc["WFS"] / 60.0, wire_diameter=0.0012,
            travel_speed=uc["TS"] * 1e-3, deposition_efficiency=0.98
        )
        area_u = proc_u.bead_area * 1e6
        bm_bw, bm_bh, _, _ = predict_mass_conserving_wetting(
            c_ar_di, c_phi_di, np.array([area_u]), np.array([uc["V"]]), np.array([uc["TS"]])
        )
        ow_bw, ow_bh = float(bm_bw[0]), float(bm_bh[0])
        hi_eff = eta_m * uc["I"] * uc["V"] / uc["TS"]
        dil_pct = 100.0 * res_u["pen_mm"] / max(res_u["bh_mm"] + res_u["pen_mm"], 1e-9)

        unk_rows.append({
            "Case": uc["Case"], "Target App": uc["Target_App"],
            "WFS (m/min)": uc["WFS"], "TS (mm/s)": uc["TS"], "I (A)": uc["I"], "V (V)": uc["V"],
            "Mapped eta": round(eta_m, 3), "Mapped ca (deg)": round(ca_m, 1), "Mapped sq (mm)": round(sq_m, 2),
            "Eff HI (J/mm)": round(hi_eff, 1), "OpenWAAM Area (mm2)": round(area_u, 2),
            "3D CFD BW (mm)": round(res_u["bw_mm"], 3),
            "CFD BW GCI Band (+-mm)": round(res_u["bw_mm"] * gci_bw_pct / 100.0, 3),
            "BeadModel BW (mm)": round(ow_bw, 3),
            "3D CFD BH (mm)": round(res_u["bh_mm"], 3),
            "CFD BH GCI Band (+-mm)": round(res_u["bh_mm"] * gci_bh_pct / 100.0, 3),
            "BeadModel BH (mm)": round(ow_bh, 3),
            "CFD Pen (mm)": round(res_u["pen_mm"], 3),
            "Dilution (%)": round(dil_pct, 1),
            "Aspect W/H": round(res_u["bw_mm"] / max(res_u["bh_mm"], 1e-6), 2),
            "T_max (K)": round(res_u["tmax_K"], 1),
            "Pool L (mm)": round(res_u["pool_L_mm"], 2), "Pool W (mm)": round(res_u["pool_W_mm"], 2),
            "CFD-BM Diff (%)": f"{100.0 * abs(res_u['bw_mm'] - ow_bw) / ow_bw:.2f} / {100.0 * abs(res_u['bh_mm'] - ow_bh) / ow_bh:.2f}",
            "Runtime (s)": round(res_u["runtime_s"], 1),
        })
        unk_results[uc["Tag"]] = {
            "meta": uc, "eta": eta_m, "ca": ca_m, "sq": sq_m,
            "cfd": res_u, "bm_bw": ow_bw, "bm_bh": ow_bh,
        }
    df_unknown = pd.DataFrame(unk_rows)

    return {
        "df_mesh": df_mesh, "df_gci": df_gci, "mesh_fields": mesh_fields, "mesh_snaps": mesh_snaps,
        "df_cfd": df_cfd, "cfd_results": cfd_results,
        "df_unknown": df_unknown, "unk_results": unk_results,
        "mapping_coeffs": {"b_eta": b_eta.tolist(), "b_ca": b_ca.tolist(), "b_sq": b_sq.tolist()},
    }
