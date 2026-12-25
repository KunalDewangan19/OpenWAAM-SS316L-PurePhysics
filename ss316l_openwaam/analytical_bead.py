"""Mass-conserving OpenWAAM BeadModel wetting calibration and cross-validation across SS316L datasets."""

from __future__ import annotations

import numpy as np
import pandas as pd
from openwaam import Process
from openwaam.robot import BeadModel

# Reference physical scales for dimensionless power-law normalization
A_WIRE_MM2 = np.pi * (1.2 ** 2) / 4.0  # 1.130973 mm^2 for d_w = 1.2 mm
V_REF = 20.0
TS_REF = 10.0


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute standard regression error metrics (R2, MAE, MSE, RMSE, MAPE, MaxAPE)."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    abs_err = np.abs(yp - yt)
    sq_err = (yp - yt) ** 2
    ss_res = float(np.sum(sq_err))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    pct_err = 100.0 * abs_err / np.maximum(np.abs(yt), 1e-12)
    return {
        "R2": float(r2),
        "MAE": float(np.mean(abs_err)),
        "MSE": float(np.mean(sq_err)),
        "RMSE": float(np.sqrt(np.mean(sq_err))),
        "MAPE (%)": float(np.mean(pct_err)),
        "Max Err (%)": float(np.max(pct_err)),
    }


def _design_matrix(A_mm2: np.ndarray, V: np.ndarray, TS: np.ndarray, regime: np.ndarray | None = None) -> np.ndarray:
    cols = [
        np.ones(len(A_mm2)),
        np.log(A_mm2 / A_WIRE_MM2),
        np.log(V / V_REF),
        np.log(TS / TS_REF),
    ]
    if regime is not None:
        cols.append(np.asarray(regime, dtype=float))
    return np.column_stack(cols)


def fit_mass_conserving_wetting(
    A_mm2: np.ndarray,
    V: np.ndarray,
    TS: np.ndarray,
    bw: np.ndarray,
    bh: np.ndarray,
    regime: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit dimensionless power laws for AR = W/H and area recovery phi_A = (2/3 W H) / A_fed."""
    X = _design_matrix(A_mm2, V, TS, regime=regime)
    ar = np.asarray(bw, dtype=float) / np.asarray(bh, dtype=float)
    phi_a = ((2.0 / 3.0) * np.asarray(bw, dtype=float) * np.asarray(bh, dtype=float)) / np.asarray(A_mm2, dtype=float)
    c_ar, *_ = np.linalg.lstsq(X, np.log(ar), rcond=None)
    c_phi, *_ = np.linalg.lstsq(X, np.log(phi_a), rcond=None)
    return c_ar, c_phi


def predict_mass_conserving_wetting(
    c_ar: np.ndarray,
    c_phi: np.ndarray,
    A_mm2: np.ndarray,
    V: np.ndarray,
    TS: np.ndarray,
    regime: np.ndarray | None = None,
    fixed_phi_a: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reconstruct exact parabolic BeadModel W and H from predicted AR and phi_A."""
    X = _design_matrix(A_mm2, V, TS, regime=regime)
    ar = np.exp(X @ c_ar)
    phi_a = np.full_like(ar, float(fixed_phi_a)) if fixed_phi_a is not None else np.exp(X @ c_phi)
    a_eff = phi_a * np.asarray(A_mm2, dtype=float)
    bh = np.sqrt(1.5 * a_eff / ar)
    bw = ar * bh
    return bw, bh, ar, phi_a


def _kfold_indices(n: int, k: int = 5, seed: int = 42) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    rng.shuffle(idx)
    return [arr for arr in np.array_split(idx, k)]


def _cross_validate_mass_conserving(
    A_mm2: np.ndarray,
    V: np.ndarray,
    TS: np.ndarray,
    bw: np.ndarray,
    bh: np.ndarray,
    regime: np.ndarray | None = None,
    k_folds: int | None = None,
    fixed_phi_a: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(A_mm2)
    bw_cv = np.zeros(n)
    bh_cv = np.zeros(n)
    folds = [[i] for i in range(n)] if k_folds is None else _kfold_indices(n, k=k_folds)
    for test_idx in folds:
        mask = np.ones(n, dtype=bool)
        mask[test_idx] = False
        reg_tr = None if regime is None else regime[mask]
        reg_te = None if regime is None else regime[test_idx]
        c_ar, c_phi = fit_mass_conserving_wetting(A_mm2[mask], V[mask], TS[mask], bw[mask], bh[mask], regime=reg_tr)
        p_bw, p_bh, _, _ = predict_mass_conserving_wetting(
            c_ar, c_phi, A_mm2[test_idx], V[test_idx], TS[test_idx], regime=reg_te, fixed_phi_a=fixed_phi_a
        )
        bw_cv[test_idx] = p_bw
        bh_cv[test_idx] = p_bh
    return bw_cv, bh_cv


def run_analytical_validation(df_di: pd.DataFrame, df_ch: pd.DataFrame, df_vg: pd.DataFrame) -> dict:
    """Execute complete pure-OpenWAAM BeadModel benchmarking with full-fit, 5-fold CV, and LOOCV."""
    # --- Di et al. (2024) [N=85, CMT] ---
    A_di = df_di["OpenWAAM Bead Area (mm2)"].to_numpy()
    V_di = df_di["Voltage (V)"].to_numpy()
    TS_di = df_di["TS (mm/s)"].to_numpy()
    y_bw_di = df_di["Exp BW (mm)"].to_numpy()
    y_bh_di = df_di["Exp BH (mm)"].to_numpy()

    # True OpenWAAM package default AR = 3.5 (openwaam/robot/bead.py)
    bw_pkg_di, bh_pkg_di = [], []
    # Constant CMT-mean AR baseline (mean AR = 2.638)
    ar_const_di = float(np.mean(y_bw_di / y_bh_di))
    bw_const_di, bh_const_di = [], []
    for _, r in df_di.iterrows():
        p = Process(
            current=r["Current (A)"], voltage=r["Voltage (V)"], efficiency=0.70,
            wire_feed_speed=r["WFS (m/min)"] / 60.0, wire_diameter=0.0012,
            travel_speed=r["TS (mm/s)"] * 1e-3, deposition_efficiency=0.98
        )
        bm_pkg = BeadModel.from_process(p)  # true default aspect_ratio = 3.5
        bm_con = BeadModel.from_process(p, aspect_ratio=ar_const_di)
        bw_pkg_di.append(bm_pkg.width * 1e3); bh_pkg_di.append(bm_pkg.height * 1e3)
        bw_const_di.append(bm_con.width * 1e3); bh_const_di.append(bm_con.height * 1e3)
    bw_pkg_di, bh_pkg_di = np.array(bw_pkg_di), np.array(bh_pkg_di)
    bw_const_di, bh_const_di = np.array(bw_const_di), np.array(bh_const_di)

    c_ar_di, c_phi_di = fit_mass_conserving_wetting(A_di, V_di, TS_di, y_bw_di, y_bh_di)
    bw_cal_di, bh_cal_di, ar_cal_di, phi_cal_di = predict_mass_conserving_wetting(c_ar_di, c_phi_di, A_di, V_di, TS_di)
    bw_strict_di, bh_strict_di, _, _ = predict_mass_conserving_wetting(c_ar_di, c_phi_di, A_di, V_di, TS_di, fixed_phi_a=1.0)
    bw_cv5_di, bh_cv5_di = _cross_validate_mass_conserving(A_di, V_di, TS_di, y_bw_di, y_bh_di, k_folds=5)
    bw_loo_di, bh_loo_di = _cross_validate_mass_conserving(A_di, V_di, TS_di, y_bw_di, y_bh_di, k_folds=None)

    # --- Chaudhari et al. (2022) [N=15, GMAW] ---
    A_ch = df_ch["OpenWAAM Bead Area (mm2)"].to_numpy()
    V_ch = df_ch["Voltage (V)"].to_numpy()
    TS_ch = df_ch["TS (mm/s)"].to_numpy()
    y_bw_ch = df_ch["Exp BW (mm)"].to_numpy()
    y_bh_ch = df_ch["Exp BH (mm)"].to_numpy()

    bw_pkg_ch, bh_pkg_ch = [], []
    ar_const_ch = float(np.mean(y_bw_ch / y_bh_ch))
    bw_const_ch, bh_const_ch = [], []
    for _, r in df_ch.iterrows():
        p = Process(
            current=160.0, voltage=r["Voltage (V)"], efficiency=0.80,
            wire_feed_speed=r["WFS (m/min)"] / 60.0, wire_diameter=0.0012,
            travel_speed=r["TS (mm/s)"] * 1e-3, deposition_efficiency=0.98
        )
        bm_pkg = BeadModel.from_process(p)
        bm_con = BeadModel.from_process(p, aspect_ratio=ar_const_ch)
        bw_pkg_ch.append(bm_pkg.width * 1e3); bh_pkg_ch.append(bm_pkg.height * 1e3)
        bw_const_ch.append(bm_con.width * 1e3); bh_const_ch.append(bm_con.height * 1e3)
    bw_pkg_ch, bh_pkg_ch = np.array(bw_pkg_ch), np.array(bh_pkg_ch)
    bw_const_ch, bh_const_ch = np.array(bw_const_ch), np.array(bh_const_ch)

    c_ar_ch, c_phi_ch = fit_mass_conserving_wetting(A_ch, V_ch, TS_ch, y_bw_ch, y_bh_ch)
    bw_cal_ch, bh_cal_ch, _, _ = predict_mass_conserving_wetting(c_ar_ch, c_phi_ch, A_ch, V_ch, TS_ch)
    bw_cv5_ch, bh_cv5_ch = _cross_validate_mass_conserving(A_ch, V_ch, TS_ch, y_bw_ch, y_bh_ch, k_folds=5)
    bw_loo_ch, bh_loo_ch = _cross_validate_mass_conserving(A_ch, V_ch, TS_ch, y_bw_ch, y_bh_ch, k_folds=None)

    # --- Unified Mass-Conserving Cohort (N=100: Di 85 + Chaudhari 15) ---
    A_uni = np.concatenate([A_di, A_ch])
    V_uni = np.concatenate([V_di, V_ch])
    TS_uni = np.concatenate([TS_di, TS_ch])
    reg_uni = np.concatenate([np.zeros(len(A_di)), np.ones(len(A_ch))])
    y_bw_uni = np.concatenate([y_bw_di, y_bw_ch])
    y_bh_uni = np.concatenate([y_bh_di, y_bh_ch])

    c_ar_uni, c_phi_uni = fit_mass_conserving_wetting(A_uni, V_uni, TS_uni, y_bw_uni, y_bh_uni, regime=reg_uni)
    bw_cal_uni, bh_cal_uni, _, _ = predict_mass_conserving_wetting(c_ar_uni, c_phi_uni, A_uni, V_uni, TS_uni, regime=reg_uni)
    bw_cv5_uni, bh_cv5_uni = _cross_validate_mass_conserving(A_uni, V_uni, TS_uni, y_bw_uni, y_bh_uni, regime=reg_uni, k_folds=5)
    bw_loo_uni, bh_loo_uni = _cross_validate_mass_conserving(A_uni, V_uni, TS_uni, y_bw_uni, y_bh_uni, regime=reg_uni, k_folds=None)

    # --- Separate Reduced-Input Taguchi L9 Cohort: Vaghasia et al. (2025) [N=9] ---
    y_bw_vg = df_vg["Exp BW (mm)"].to_numpy()
    y_bh_vg = df_vg["Exp BH (mm)"].to_numpy()
    X_vg = np.column_stack([
        np.ones(len(df_vg)),
        np.log(df_vg["Voltage (V)"].to_numpy() / V_REF),
        np.log(df_vg["GMR (%CO2)"].to_numpy() / 3.0),
        np.log(df_vg["TS (mm/s)"].to_numpy() / 26.0),
    ])
    c_bw_vg, *_ = np.linalg.lstsq(X_vg, np.log(y_bw_vg), rcond=None)
    c_bh_vg, *_ = np.linalg.lstsq(X_vg, np.log(y_bh_vg), rcond=None)
    bw_cal_vg, bh_cal_vg = np.exp(X_vg @ c_bw_vg), np.exp(X_vg @ c_bh_vg)

    bw_loo_vg, bh_loo_vg = np.zeros(len(df_vg)), np.zeros(len(df_vg))
    for i in range(len(df_vg)):
        m = np.arange(len(df_vg)) != i
        cbw, *_ = np.linalg.lstsq(X_vg[m], np.log(y_bw_vg[m]), rcond=None)
        cbh, *_ = np.linalg.lstsq(X_vg[m], np.log(y_bh_vg[m]), rcond=None)
        bw_loo_vg[i] = np.exp(X_vg[i] @ cbw)
        bh_loo_vg[i] = np.exp(X_vg[i] @ cbh)

    # Row-by-row validation tables
    df_err_di = pd.DataFrame({
        "Run": df_di["Run"], "WFS": df_di["WFS (m/min)"], "TS": df_di["TS (mm/s)"],
        "I (A)": df_di["Current (A)"], "V (V)": df_di["Voltage (V)"],
        "A_fed (mm2)": np.round(A_di, 3),
        "Exp BW": y_bw_di, "Pkg Default BW": np.round(bw_pkg_di, 3),
        "Calib Full BW": np.round(bw_cal_di, 3), "LOOCV BW": np.round(bw_loo_di, 3),
        "LOOCV BW Err (%)": np.round(100 * np.abs(bw_loo_di - y_bw_di) / y_bw_di, 2),
        "Exp BH": y_bh_di, "Pkg Default BH": np.round(bh_pkg_di, 3),
        "Calib Full BH": np.round(bh_cal_di, 3), "LOOCV BH": np.round(bh_loo_di, 3),
        "LOOCV BH Err (%)": np.round(100 * np.abs(bh_loo_di - y_bh_di) / y_bh_di, 2),
    })

    df_err_ch = pd.DataFrame({
        "Run": df_ch["Run"], "WFS": df_ch["WFS (m/min)"], "TS (mm/min)": df_ch["TS (mm/min)"], "V (V)": df_ch["Voltage (V)"],
        "A_fed (mm2)": np.round(A_ch, 3),
        "Exp BW": y_bw_ch, "Pkg Default BW": np.round(bw_pkg_ch, 3),
        "Calib Full BW": np.round(bw_cal_ch, 3), "LOOCV BW": np.round(bw_loo_ch, 3),
        "LOOCV BW Err (%)": np.round(100 * np.abs(bw_loo_ch - y_bw_ch) / y_bw_ch, 2),
        "Exp BH": y_bh_ch, "Pkg Default BH": np.round(bh_pkg_ch, 3),
        "Calib Full BH": np.round(bh_cal_ch, 3), "LOOCV BH": np.round(bh_loo_ch, 3),
        "LOOCV BH Err (%)": np.round(100 * np.abs(bh_loo_ch - y_bh_ch) / y_bh_ch, 2),
    })

    df_err_vg = pd.DataFrame({
        "Run": df_vg["Run"], "V (V)": df_vg["Voltage (V)"], "GMR (%CO2)": df_vg["GMR (%CO2)"], "TS (mm/s)": df_vg["TS (mm/s)"],
        "Exp BW": y_bw_vg, "Full BW": np.round(bw_cal_vg, 3), "LOOCV BW": np.round(bw_loo_vg, 3),
        "LOOCV BW Err (%)": np.round(100 * np.abs(bw_loo_vg - y_bw_vg) / y_bw_vg, 2),
        "Exp BH": y_bh_vg, "Full BH": np.round(bh_cal_vg, 3), "LOOCV BH": np.round(bh_loo_vg, 3),
        "LOOCV BH Err (%)": np.round(100 * np.abs(bh_loo_vg - y_bh_vg) / y_bh_vg, 2),
    })

    summary_rows = []
    specs = [
        ("Di et al. (2024) [N=85]",        "BW", "OpenWAAM Default (AR=3.50)",               "Full",   y_bw_di, bw_pkg_di),
        ("Di et al. (2024) [N=85]",        "BW", f"Constant-AR BeadModel (AR={ar_const_di:.2f})", "Full", y_bw_di, bw_const_di),
        ("Di et al. (2024) [N=85]",        "BW", "Mass-Conserving Wetting (phi_A=1)",        "Full",   y_bw_di, bw_strict_di),
        ("Di et al. (2024) [N=85]",        "BW", "Calibrated Mass-Conserving (AR, phi_A)",   "Full",   y_bw_di, bw_cal_di),
        ("Di et al. (2024) [N=85]",        "BW", "Calibrated Mass-Conserving (AR, phi_A)",   "5-Fold", y_bw_di, bw_cv5_di),
        ("Di et al. (2024) [N=85]",        "BW", "Calibrated Mass-Conserving (AR, phi_A)",   "LOOCV",  y_bw_di, bw_loo_di),
        ("Di et al. (2024) [N=85]",        "BH", "OpenWAAM Default (AR=3.50)",               "Full",   y_bh_di, bh_pkg_di),
        ("Di et al. (2024) [N=85]",        "BH", f"Constant-AR BeadModel (AR={ar_const_di:.2f})", "Full", y_bh_di, bh_const_di),
        ("Di et al. (2024) [N=85]",        "BH", "Mass-Conserving Wetting (phi_A=1)",        "Full",   y_bh_di, bh_strict_di),
        ("Di et al. (2024) [N=85]",        "BH", "Calibrated Mass-Conserving (AR, phi_A)",   "Full",   y_bh_di, bh_cal_di),
        ("Di et al. (2024) [N=85]",        "BH", "Calibrated Mass-Conserving (AR, phi_A)",   "5-Fold", y_bh_di, bh_cv5_di),
        ("Di et al. (2024) [N=85]",        "BH", "Calibrated Mass-Conserving (AR, phi_A)",   "LOOCV",  y_bh_di, bh_loo_di),
        ("Chaudhari et al. (2022) [N=15]", "BW", "OpenWAAM Default (AR=3.50)",               "Full",   y_bw_ch, bw_pkg_ch),
        ("Chaudhari et al. (2022) [N=15]", "BW", "Calibrated Mass-Conserving (AR, phi_A)",   "Full",   y_bw_ch, bw_cal_ch),
        ("Chaudhari et al. (2022) [N=15]", "BW", "Calibrated Mass-Conserving (AR, phi_A)",   "LOOCV",  y_bw_ch, bw_loo_ch),
        ("Chaudhari et al. (2022) [N=15]", "BH", "OpenWAAM Default (AR=3.50)",               "Full",   y_bh_ch, bh_pkg_ch),
        ("Chaudhari et al. (2022) [N=15]", "BH", "Calibrated Mass-Conserving (AR, phi_A)",   "Full",   y_bh_ch, bw_cal_ch*0 + bh_cal_ch),
        ("Chaudhari et al. (2022) [N=15]", "BH", "Calibrated Mass-Conserving (AR, phi_A)",   "LOOCV",  y_bh_ch, bh_loo_ch),
        ("Unified Mass-Conserving [N=100]","BW", "Unified (AR, phi_A + Regime)",             "Full",   y_bw_uni, bw_cal_uni),
        ("Unified Mass-Conserving [N=100]","BW", "Unified (AR, phi_A + Regime)",             "5-Fold", y_bw_uni, bw_cv5_uni),
        ("Unified Mass-Conserving [N=100]","BW", "Unified (AR, phi_A + Regime)",             "LOOCV",  y_bw_uni, bw_loo_uni),
        ("Unified Mass-Conserving [N=100]","BH", "Unified (AR, phi_A + Regime)",             "Full",   y_bh_uni, bh_cal_uni),
        ("Unified Mass-Conserving [N=100]","BH", "Unified (AR, phi_A + Regime)",             "5-Fold", y_bh_uni, bh_cv5_uni),
        ("Unified Mass-Conserving [N=100]","BH", "Unified (AR, phi_A + Regime)",             "LOOCV",  y_bh_uni, bh_loo_uni),
        ("Vaghasia et al. (2025) [N=9]*",  "BW", "Taguchi Power-Law (V, GMR, TS)",           "Full",   y_bw_vg, bw_cal_vg),
        ("Vaghasia et al. (2025) [N=9]*",  "BW", "Taguchi Power-Law (V, GMR, TS)",           "LOOCV",  y_bw_vg, bw_loo_vg),
        ("Vaghasia et al. (2025) [N=9]*",  "BH", "Taguchi Power-Law (V, GMR, TS)",           "Full",   y_bh_vg, bh_cal_vg),
        ("Vaghasia et al. (2025) [N=9]*",  "BH", "Taguchi Power-Law (V, GMR, TS)",           "LOOCV",  y_bh_vg, bh_loo_vg),
    ]
    for ds, tgt, mname, eval_mode, yt, yp in specs:
        summary_rows.append({
            "Dataset": ds, "Target": tgt, "Model": mname, "Eval": eval_mode,
            **compute_metrics(yt, yp),
        })

    df_summary = pd.DataFrame(summary_rows)
    coeffs = {
        "di_c_ar": c_ar_di.tolist(),
        "di_c_phi": c_phi_di.tolist(),
        "ch_c_ar": c_ar_ch.tolist(),
        "ch_c_phi": c_phi_ch.tolist(),
        "uni_c_ar": c_ar_uni.tolist(),
        "uni_c_phi": c_phi_uni.tolist(),
        "vg_c_bw": c_bw_vg.tolist(),
        "vg_c_bh": c_bh_vg.tolist(),
        "ar_const_di": ar_const_di,
        "ar_const_ch": ar_const_ch,
        "di_loocv_bw_rmse": compute_metrics(y_bw_di, bw_loo_di)["RMSE"],
        "di_loocv_bh_rmse": compute_metrics(y_bh_di, bh_loo_di)["RMSE"],
    }
    predictions = {
        "y_bw_di": y_bw_di, "y_bh_di": y_bh_di,
        "bw_pkg_di": bw_pkg_di, "bh_pkg_di": bh_pkg_di,
        "bw_cal_di": bw_cal_di, "bh_cal_di": bh_cal_di,
        "bw_loo_di": bw_loo_di, "bh_loo_di": bh_loo_di,
        "y_bw_ch": y_bw_ch, "y_bh_ch": y_bh_ch,
        "bw_pkg_ch": bw_pkg_ch, "bh_pkg_ch": bh_pkg_ch,
        "bw_cal_ch": bw_cal_ch, "bh_cal_ch": bh_cal_ch,
        "bw_loo_ch": bw_loo_ch, "bh_loo_ch": bh_loo_ch,
        "y_bw_vg": y_bw_vg, "y_bh_vg": y_bh_vg,
        "bw_cal_vg": bw_cal_vg, "bh_cal_vg": bh_cal_vg,
        "bw_loo_vg": bw_loo_vg, "bh_loo_vg": bh_loo_vg,
    }
    return {
        "df_err_di": df_err_di,
        "df_err_ch": df_err_ch,
        "df_err_vg": df_err_vg,
        "df_summary": df_summary,
        "coeffs": coeffs,
        "predictions": predictions,
    }
