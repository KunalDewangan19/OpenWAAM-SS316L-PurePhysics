"""600-DPI publication figures and transient/3D GIF animations for SS316L OpenWAAM."""

from __future__ import annotations

import io
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from openwaam import get_material


def configure_style() -> None:
    """Configure crisp, publication-grade 600-DPI Matplotlib styling sized for A4 textwidth."""
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 600,
        "font.family": "DejaVu Sans",
        "font.size": 8.6,
        "axes.titlesize": 9.3,
        "axes.titleweight": "bold",
        "axes.titlepad": 7,
        "axes.labelsize": 8.6,
        "axes.labelweight": "bold",
        "axes.labelpad": 4,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.4,
        "legend.framealpha": 0.94,
        "legend.edgecolor": "#cbd5e1",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def save_fig_600dpi(fig: plt.Figure, out_path: str) -> None:
    """Save figure strictly at 600 DPI with tight white background."""
    fig.savefig(out_path, dpi=600, bbox_inches="tight", pad_inches=0.14, facecolor="white")
    plt.close(fig)


def fig_to_pil(fig: plt.Figure, dpi: int = 160) -> Image.Image:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", pad_inches=0.12, facecolor="white")
    buf.seek(0)
    img = Image.open(buf).convert("RGB")
    plt.close(fig)
    return img


def save_gif(frames: list[Image.Image], out_path: str, duration_ms: int = 280) -> None:
    w0, h0 = frames[0].size
    norm = [f.resize((w0, h0), Image.Resampling.LANCZOS) if f.size != (w0, h0) else f for f in frames]
    norm[0].save(
        out_path, format="GIF", save_all=True, append_images=norm[1:],
        duration=duration_ms, loop=0, optimize=True
    )


def generate_all_visuals(
    df_comp, df_di, df_ch, df_vg,
    ana_res: dict, cfd_res: dict, part_res: dict,
    fig_dir: str, anim_dir: str,
) -> None:
    """Generate all 600-DPI manuscript figures, individual regime/part plots, and 13 GIF animations."""
    configure_style()
    ss316l = get_material("316L")

    # ==========================================================================
    # FIGURE 1: Wire Compositions (3 Studies) & SS316L Thermal Transition Model
    # ==========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.35), constrained_layout=True)
    elems = ["Cr", "Ni", "Mo", "Mn", "Si"]
    x = np.arange(len(elems))
    w = 0.24
    s_cols = ["#1d4ed8", "#dc2626", "#059669"]
    for i, (_, r) in enumerate(df_comp.iterrows()):
        axes[0].bar(x + (i - 1.0) * w, [r[e] for e in elems], width=w, color=s_cols[i],
                    edgecolor="#0f172a", linewidth=0.55, label=r["Study"])
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(elems, fontweight="bold")
    axes[0].set_ylabel("Composition (wt.%)")
    axes[0].set_ylim(0, 22.0)
    axes[0].set_title("(a) ER316L/SS316L Wire Chemistry (3 Studies)")
    axes[0].legend(loc="upper right", frameon=True)

    T_grid = np.linspace(300, 3150, 320)
    k_prof = np.where(
        T_grid < ss316l.T_solidus, ss316l.k_solid,
        np.where(T_grid > ss316l.T_liquidus, ss316l.k_liquid,
                 ss316l.k_solid + (ss316l.k_liquid - ss316l.k_solid) * (T_grid - ss316l.T_solidus) / (ss316l.T_liquidus - ss316l.T_solidus))
    )
    cp_prof = np.where(
        T_grid < ss316l.T_solidus, ss316l.cp_solid,
        np.where(T_grid > ss316l.T_liquidus, ss316l.cp_liquid,
                 ss316l.cp_solid + (ss316l.cp_liquid - ss316l.cp_solid) * (T_grid - ss316l.T_solidus) / (ss316l.T_liquidus - ss316l.T_solidus))
    )
    axes[1].axvspan(ss316l.T_solidus, ss316l.T_liquidus, color="#fde68a", alpha=0.6,
                    label=f"Mushy ({ss316l.T_solidus:.0f}-{ss316l.T_liquidus:.0f} K)")
    l1, = axes[1].plot(T_grid, k_prof, color="#1d4ed8", lw=2.0, label="$k(T)$ (W/(m K))")
    l2 = axes[1].axvline(ss316l.T_boil, color="#dc2626", ls=":", lw=1.4, label=f"$T_b$ = {ss316l.T_boil:.0f} K")
    axes[1].set_xlabel("Temperature $T$ (K)")
    axes[1].set_ylabel("Conductivity $k$ (W/(m K))", color="#1d4ed8")
    axes[1].set_ylim(20, 34)
    ax1r = axes[1].twinx()
    l3, = ax1r.plot(T_grid, cp_prof, color="#059669", ls="--", lw=1.9, label="$c_p(T)$ (J/(kg K))")
    ax1r.set_ylabel("Specific Heat $c_p$ (J/(kg K))", color="#059669")
    ax1r.set_ylim(540, 840)
    ax1r.spines["top"].set_visible(False)
    axes[1].set_title("(b) Solid-Mushy-Liquid Thermal Transition")
    h1, lb1 = axes[1].get_legend_handles_labels()
    h2, lb2 = ax1r.get_legend_handles_labels()
    axes[1].legend(h1 + h2, lb1 + lb2, loc="upper left", fontsize=6.8, frameon=True)
    save_fig_600dpi(fig, os.path.join(fig_dir, "Fig_01_SS316L_Properties_Compositions.png"))

    # ==========================================================================
    # FIGURE 2: Unified Literature Envelope & Mass Conservation Check (N=109/100)
    # ==========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 6.2), constrained_layout=True)
    sc1 = axes[0, 0].scatter(df_di["WFS (m/min)"], df_di["TS (mm/s)"], c=df_di["Exp BW (mm)"],
                             cmap="viridis", s=34, edgecolors="#0f172a", lw=0.35)
    fig.colorbar(sc1, ax=axes[0, 0], pad=0.02, label="Exp. BW (mm)")
    axes[0, 0].set_title("(a) CMT Bead Width Map (Di et al., N=85)")
    axes[0, 0].set_xlabel("Wire Feed Speed WFS (m/min)")
    axes[0, 0].set_ylabel("Travel Speed TS (mm/s)")

    sc2 = axes[0, 1].scatter(df_di["WFS (m/min)"], df_di["TS (mm/s)"], c=df_di["Exp BH (mm)"],
                             cmap="plasma", s=34, edgecolors="#0f172a", lw=0.35)
    fig.colorbar(sc2, ax=axes[0, 1], pad=0.02, label="Exp. BH (mm)")
    axes[0, 1].set_title("(b) CMT Bead Height Map (Di et al., N=85)")
    axes[0, 1].set_xlabel("Wire Feed Speed WFS (m/min)")
    axes[0, 1].set_ylabel("Travel Speed TS (mm/s)")

    axes[1, 0].scatter(df_di["Exp BW (mm)"], df_di["Exp BH (mm)"], c="#1d4ed8", s=28, alpha=0.82,
                       edgecolors="#0f172a", lw=0.3, label="Di et al. (2024) CMT [N=85]")
    axes[1, 0].scatter(df_ch["Exp BW (mm)"], df_ch["Exp BH (mm)"], c="#dc2626", marker="s", s=34, alpha=0.88,
                       edgecolors="#0f172a", lw=0.3, label="Chaudhari et al. (2022) GMAW [N=15]")
    axes[1, 0].scatter(df_vg["Exp BW (mm)"], df_vg["Exp BH (mm)"], c="#d97706", marker="D", s=36, alpha=0.90,
                       edgecolors="#0f172a", lw=0.3, label="Vaghasia et al. (2025) Taguchi [N=9]")
    axes[1, 0].set_title("(c) Unified SS316L Bead Envelope (N=109)")
    axes[1, 0].set_xlabel("Experimental Bead Width (mm)")
    axes[1, 0].set_ylabel("Experimental Bead Height (mm)")
    axes[1, 0].legend(loc="upper left", fontsize=6.7, frameon=True)

    a_line = np.linspace(5, 55, 100)
    axes[1, 1].plot(a_line, a_line, "k--", lw=1.1, label="1:1 Conservation ($\\phi_A = 1.0$)")
    axes[1, 1].plot(a_line, 0.70 * a_line, "k:", lw=1.0, label="$\\phi_A = 0.70$ Dilution Ref.")
    axes[1, 1].scatter(df_di["OpenWAAM Bead Area (mm2)"], df_di["Exp Parabolic Area (mm2)"],
                       c="#1d4ed8", s=28, alpha=0.8, edgecolors="#0f172a", lw=0.3, label="Di et al. (2024) [N=85]")
    axes[1, 1].scatter(df_ch["OpenWAAM Bead Area (mm2)"], df_ch["Exp Parabolic Area (mm2)"],
                       c="#dc2626", marker="s", s=34, alpha=0.85, edgecolors="#0f172a", lw=0.3, label="Chaudhari et al. (2022) [N=15]")
    axes[1, 1].set_title("(d) Mass Conservation Check (Full-Input N=100)")
    axes[1, 1].set_xlabel("OpenWAAM Fed Wire Area $A_{\\mathrm{fed}}$ (mm$^2$)")
    axes[1, 1].set_ylabel("Exp. Parabolic Area $\\frac{2}{3}WH$ (mm$^2$)")
    axes[1, 1].legend(loc="upper left", fontsize=6.7, frameon=True)
    save_fig_600dpi(fig, os.path.join(fig_dir, "Fig_02_Literature_Envelope_Mass_Conservation.png"))

    # ==========================================================================
    # FIGURE 2B: Statistical Data Distributions & Pearson Correlation Map
    # ==========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 5.5), constrained_layout=True)

    # (a) Histogram & Density of Bead Width (N=109) across cohorts
    bins_bw = np.linspace(4.8, 11.4, 15)
    axes[0, 0].hist(df_di["Exp BW (mm)"], bins=bins_bw, density=True, alpha=0.58, color="#1d4ed8",
                    edgecolor="#0f172a", lw=0.45, label=f"Di CMT [N=85, mean={df_di['Exp BW (mm)'].mean():.2f}]")
    axes[0, 0].hist(df_ch["Exp BW (mm)"], bins=bins_bw, density=True, alpha=0.48, color="#dc2626",
                    edgecolor="#0f172a", lw=0.45, label=f"Chaudhari GMAW [N=15, mean={df_ch['Exp BW (mm)'].mean():.2f}]")
    axes[0, 0].hist(df_vg["Exp BW (mm)"], bins=bins_bw, density=True, alpha=0.48, color="#d97706",
                    edgecolor="#0f172a", lw=0.45, label=f"Vaghasia Taguchi [N=9, mean={df_vg['Exp BW (mm)'].mean():.2f}]")
    axes[0, 0].axvline(df_di["Exp BW (mm)"].mean(), color="#1e3a8a", ls="--", lw=1.2)
    axes[0, 0].axvline(df_ch["Exp BW (mm)"].mean(), color="#991b1b", ls=":", lw=1.3)
    axes[0, 0].set_title("(a) Bead Width Distribution Across Studies (N=109)")
    axes[0, 0].set_xlabel("Experimental Bead Width BW (mm)")
    axes[0, 0].set_ylabel("Probability Density")
    axes[0, 0].legend(loc="upper right", fontsize=6.0, frameon=True)

    # (b) Boxplot of Dimensionless Aspect Ratio (AR) & Area Recovery (phi_A)
    bp_data = [
        df_di["Exp Aspect Ratio (W/H)"].to_numpy(),
        df_ch["Exp Aspect Ratio (W/H)"].to_numpy(),
        df_vg["Exp Aspect Ratio (W/H)"].to_numpy(),
        df_di["Area Recovery phi_A"].to_numpy(),
        df_ch["Area Recovery phi_A"].to_numpy(),
    ]
    bp_lbl = ["Di\nAR", "Ch.\nAR", "Vg.\nAR", "Di\n$\\phi_A$", "Ch.\n$\\phi_A$"]
    bp = axes[0, 1].boxplot(bp_data, patch_artist=True, widths=0.52,
                            medianprops=dict(color="#0f172a", lw=1.5),
                            whiskerprops=dict(lw=0.9), capprops=dict(lw=0.9))
    bp_cols = ["#93c5fd", "#fca5a5", "#fcd34d", "#bfdbfe", "#fecaca"]
    for patch, col in zip(bp["boxes"], bp_cols):
        patch.set_facecolor(col)
        patch.set_edgecolor("#0f172a")
        patch.set_linewidth(0.7)
    axes[0, 1].set_xticks([1, 2, 3, 4, 5])
    axes[0, 1].set_xticklabels(bp_lbl, fontsize=7.4)
    axes[0, 1].axhline(1.0, color="#059669", ls="--", lw=0.9, label="$\\phi_A = 1.0$ Closure")
    axes[0, 1].set_title("(b) Quartile Spread of Aspect Ratio & Area Recovery")
    axes[0, 1].set_ylabel("Dimensionless Value ($W/H$ or $\\phi_A$)")
    axes[0, 1].legend(loc="upper right", fontsize=6.5, frameon=True)

    # (c) Parametric Operating Space WFS vs TS (N=100) + Lab Validation U1-U3
    wfs_g = np.linspace(2.6, 8.8, 120)
    for af_iso, frac_pos, y_off, ha_align in [(10.0, 0.06, -0.52, "left"), (18.0, 0.88, 0.28, "center"), (35.0, 0.72, -0.55, "center")]:
        ts_iso = (0.98 * np.pi * (1.2 ** 2) / 4.0) * (wfs_g * 1e3 / 60.0) / af_iso
        m_v = (ts_iso >= 1.8) & (ts_iso <= 14.5)
        if m_v.any():
            axes[1, 0].plot(wfs_g[m_v], ts_iso[m_v], "k:", lw=0.85, alpha=0.65)
            v_idx = np.where(m_v)[0]
            idx_m = v_idx[min(len(v_idx) - 1, max(0, int(len(v_idx) * frac_pos)))]
            axes[1, 0].text(
                wfs_g[idx_m], ts_iso[idx_m] + y_off, f"$A_{{\\mathrm{{fed}}}}$={af_iso:.0f}",
                fontsize=6.0, color="#334155", ha=ha_align, va="center", zorder=6,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88),
            )
    axes[1, 0].scatter(df_di["WFS (m/min)"], df_di["TS (mm/s)"], c="#2563eb", s=22, alpha=0.72,
                       edgecolors="#0f172a", lw=0.25, label="Di CMT [N=85]")
    axes[1, 0].scatter(df_ch["WFS (m/min)"], df_ch["TS (mm/s)"], c="#dc2626", marker="s", s=26, alpha=0.78,
                       edgecolors="#0f172a", lw=0.25, label="Chaudhari [N=15]")
    df_unk_m = cfd_res["df_unknown"]
    axes[1, 0].scatter(df_unk_m["WFS (m/min)"], df_unk_m["TS (mm/s)"], c="#10b981", marker="*", s=110,
                       edgecolors="#0f172a", lw=0.55, zorder=5, label="Validation U1-U3")
    for i_u, ru in df_unk_m.iterrows():
        axes[1, 0].annotate(f"U{i_u+1}", (ru["WFS (m/min)"], ru["TS (mm/s)"]),
                            textcoords="offset points", xytext=(4, 4), fontsize=6.8, fontweight="bold", color="#065f46")
    axes[1, 0].set_title("(c) Feed-Speed Coverage Envelope (N=100 + U1-U3)")
    axes[1, 0].set_xlabel("Wire Feed Speed WFS (m/min)")
    axes[1, 0].set_ylabel("Travel Speed TS (mm/s)")
    axes[1, 0].set_xlim(2.5, 8.8); axes[1, 0].set_ylim(1.5, 15.0)
    axes[1, 0].legend(loc="upper left", fontsize=6.2, frameon=True)

    # (d) Pearson Correlation Matrix Heatmap (Di et al., N=85)
    corr_cols = ["WFS (m/min)", "TS (mm/s)", "Current (A)", "Voltage (V)",
                 "Heat Input (J/mm)", "OpenWAAM Bead Area (mm2)", "Exp BW (mm)", "Exp BH (mm)"]
    short_c = ["WFS", "TS", "I", "V", "HI", "$A_{\\mathrm{fed}}$", "BW", "BH"]
    cmat = df_di[corr_cols].corr().to_numpy()
    im_corr = axes[1, 1].imshow(cmat, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto")
    axes[1, 1].set_xticks(np.arange(len(short_c))); axes[1, 1].set_xticklabels(short_c, fontsize=6.7, rotation=35, ha="right")
    axes[1, 1].set_yticks(np.arange(len(short_c))); axes[1, 1].set_yticklabels(short_c, fontsize=6.7)
    for r_i in range(len(short_c)):
        for c_j in range(len(short_c)):
            v_ij = cmat[r_i, c_j]
            axes[1, 1].text(c_j, r_i, f"{v_ij:.2f}", ha="center", va="center",
                            fontsize=5.6, color="white" if abs(v_ij) > 0.58 else "#0f172a", fontweight="bold")
    axes[1, 1].grid(False)
    fig.colorbar(im_corr, ax=axes[1, 1], shrink=0.90, pad=0.02, label="Pearson $r$")
    axes[1, 1].set_title("(d) Pearson Correlation Matrix (CMT, N=85)")
    save_fig_600dpi(fig, os.path.join(fig_dir, "Fig_02b_Data_Distributions_Correlations.png"))

    # ==========================================================================
    # FIGURE 3: Fixed-Physics 3-Grid Roache GCI & Wetting Calibration (Run #14)
    # ==========================================================================
    df_mesh = cfd_res["df_mesh"]
    df_gci = cfd_res["df_gci"]
    mesh_fields = cfd_res["mesh_fields"]
    mesh_snaps = cfd_res["mesh_snaps"]
    EXP_BW_REF, EXP_BH_REF = 7.640, 3.180

    fig, axes = plt.subplots(2, 2, figsize=(8.4, 6.2), constrained_layout=True)
    x = np.arange(len(df_mesh))
    w = 0.25
    short_lbl = ["U0\n0.50 mm\nUncal", "G3\n0.65 mm\nCalib", "G2\n0.50 mm\nCalib", "G1\n0.38 mm\nCalib"]
    axes[0, 0].bar(x - w, df_mesh["BW Err (%)"], width=w, color="#1d4ed8", edgecolor="#0f172a", lw=0.5, label="BW Err (%)")
    axes[0, 0].bar(x,     df_mesh["BH Err (%)"], width=w, color="#dc2626", edgecolor="#0f172a", lw=0.5, label="BH Err (%)")
    axes[0, 0].bar(x + w, df_mesh["Mean Err (%)"], width=w, color="#059669", edgecolor="#0f172a", lw=0.5, label="Mean Err (%)")
    axes[0, 0].axhline(5.0, color="#0f172a", ls="--", lw=1.0, label="5% Target")
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(short_lbl, fontsize=7.4)
    axes[0, 0].set_ylim(0, max(df_mesh[["BW Err (%)", "BH Err (%)"]].to_numpy().max() * 1.25, 12.0))
    axes[0, 0].set_ylabel("Relative Error (%)")
    axes[0, 0].set_title("(a) Calibration Ablation & 3-Grid Error")
    axes[0, 0].legend(loc="upper right", ncol=2, fontsize=6.6, frameon=True)

    gci_sub = df_mesh.iloc[1:].copy()
    ax_b = axes[0, 1]
    l1, = ax_b.plot(gci_sub["h (mm)"], gci_sub["CFD BW (mm)"], "o-", color="#1d4ed8", lw=1.9, ms=6, label="CFD BW (mm)")
    ax_b.axhline(EXP_BW_REF, color="#1d4ed8", ls=":", lw=1.2, label=f"Exp BW ({EXP_BW_REF:.2f} mm)")
    ax_b.set_xlabel("Grid Spacing $h$ (mm)")
    ax_b.set_ylabel("Bead Width (mm)", color="#1d4ed8")
    ax_b.set_ylim(6.8, 8.4)
    ax_b.invert_xaxis()
    ax_b2 = ax_b.twinx()
    l2, = ax_b2.plot(gci_sub["h (mm)"], gci_sub["CFD BH (mm)"], "s--", color="#dc2626", lw=1.9, ms=6, label="CFD BH (mm)")
    ax_b2.axhline(EXP_BH_REF, color="#dc2626", ls=":", lw=1.2, label=f"Exp BH ({EXP_BH_REF:.2f} mm)")
    ax_b2.set_ylabel("Bead Height (mm)", color="#dc2626")
    ax_b2.set_ylim(2.6, 3.5)
    ax_b2.spines["top"].set_visible(False)
    gci_bw_val = df_gci.loc[df_gci["Quantity"] == "Bead Width (BW)", "GCI_21 (%)"].iloc[0]
    gci_bh_val = df_gci.loc[df_gci["Quantity"] == "Bead Height (BH)", "GCI_21 (%)"].iloc[0]
    ax_b.set_title(f"(b) 3-Grid Convergence ($\\mathrm{{GCI}}_{{21}}$: BW {gci_bw_val:.2f}%, BH {gci_bh_val:.2f}%)")
    h1_l, lb1_l = ax_b.get_legend_handles_labels()
    h2_l, lb2_l = ax_b2.get_legend_handles_labels()
    ax_b.legend(h1_l + h2_l, lb1_l + lb2_l, loc="lower left", fontsize=6.4, ncol=2, frameon=True)

    ax_cfds = []
    for ax_c, tag_key, title_c in [
        (axes[1, 0], "U0: Medium Uncal (h=0.50mm)", "(c) Uncalibrated Baseline U0 ($\\theta_c=90^\\circ, \\eta=0.70$)"),
        (axes[1, 1], "G2: Medium Calib (h=0.50mm)", "(d) Calibrated Mesh G2 ($\\theta_c=122^\\circ, \\eta=0.62$)"),
    ]:
        r_obj = mesh_fields[tag_key]
        h_mm = r_obj["h_mm"]
        ks = r_obj["ks"]
        y_mm = np.arange(r_obj["ny"]) * h_mm
        z_mm = np.arange(r_obj["nz"]) * h_mm
        T_h = r_obj["T_yz_half"]
        a_h = r_obj["a_yz_half"]
        T_yz = np.vstack([np.where(a_h > 0.3, T_h, np.nan)[::-1], np.where(a_h > 0.3, T_h, np.nan)])
        a_yz = np.vstack([a_h[::-1], a_h])
        y_sym = np.concatenate([-y_mm[::-1], y_mm])
        im_c = ax_c.pcolormesh(y_sym, z_mm, T_yz.T, cmap="inferno", vmin=300, vmax=2500, shading="auto")
        ax_c.contour(y_sym, z_mm, a_yz.T, levels=[0.5], colors="cyan", linewidths=1.4)
        y_exp = np.linspace(-EXP_BW_REF / 2, EXP_BW_REF / 2, 120)
        z_exp = ks * h_mm + EXP_BH_REF * (1.0 - (2.0 * y_exp / EXP_BW_REF) ** 2)
        ax_c.plot(y_exp, z_exp, color="#facc15", ls="--", lw=1.7, label="Exp. Bead (Run #14)")
        ax_c.axhline(ks * h_mm, color="#94a3b8", ls=":", lw=0.9, label="Substrate Top")
        ax_c.set_facecolor("#0f172a")
        ax_c.set_title(title_c)
        ax_c.set_xlabel("Transverse $y$ (mm)")
        ax_c.set_ylabel("Height $z$ (mm)")
        ax_c.legend(loc="upper right", fontsize=6.5, frameon=True)
        ax_cfds.append(ax_c)
    fig.colorbar(im_c, ax=ax_cfds, shrink=0.92, pad=0.02, label="$T$ (K)")
    save_fig_600dpi(fig, os.path.join(fig_dir, "Fig_03_GCI_and_Wetting_Calibration.png"))

    # Animation 1: Mesh & Calibration Evolution
    anim_mesh = []
    tags_anim = [
        "U0: Medium Uncal (h=0.50mm)", "G3: Coarse Calib (h=0.65mm)",
        "G2: Medium Calib (h=0.50mm)", "G1: Fine Calib   (h=0.38mm)",
    ]
    n_snap_m = len(mesh_snaps[tags_anim[0]][0])
    for f_idx in range(n_snap_m):
        fig_a, axes_a = plt.subplots(2, 2, figsize=(9.6, 5.8), constrained_layout=True)
        for idx, tkey in enumerate(tags_anim):
            ax = axes_a[idx // 2, idx % 2]
            snaps, h_mm = mesh_snaps[tkey]
            t_cur, T_xz, a_xz, tx = snaps[f_idx]
            x_mm = np.arange(T_xz.shape[0]) * h_mm
            z_mm = np.arange(T_xz.shape[1]) * h_mm
            ax.pcolormesh(x_mm, z_mm, np.where(a_xz > 0.3, T_xz, np.nan).T, cmap="inferno", vmin=300, vmax=2500, shading="auto")
            ax.contour(x_mm, z_mm, a_xz.T, levels=[0.5], colors="cyan", linewidths=1.3)
            if T_xz.max() > ss316l.T_liquidus:
                ax.contour(x_mm, z_mm, T_xz.T, levels=[ss316l.T_liquidus], colors="lime", linewidths=0.9, linestyles="--")
            ax.axvline(tx, color="white", ls=":", lw=1.0)
            ax.set_facecolor("#0f172a")
            ax.set_title(f"{tkey} | t={t_cur:.2f} s", fontsize=8.5)
            ax.set_xlabel("$x$ (mm)")
            ax.set_ylabel("$z$ (mm)")
        fig_a.suptitle("SS316L Mesh Independence & Calibration Evolution (Run #14)", fontsize=10.5, fontweight="bold")
        anim_mesh.append(fig_to_pil(fig_a, dpi=140))
    save_gif(anim_mesh, os.path.join(anim_dir, "Animation_01_SS316L_Mesh_GCI_Calibration.gif"), duration_ms=320)

    # ==========================================================================
    # FIGURE 4 + INDIVIDUAL C1-C4 PLOTS & GIFS
    # ==========================================================================
    df_cfd = cfd_res["df_cfd"]
    cfd_results = cfd_res["cfd_results"]

    # Individual 3-panel plots + transient GIFs for C1-C4
    for idx, (tag, bundle) in enumerate(cfd_results.items()):
        c = bundle["meta"]
        r_cal = bundle["calib"]
        h_mm = r_cal["h_mm"]
        ks = r_cal["ks"]
        x_mm = np.arange(r_cal["nx"]) * h_mm
        y_mm = np.arange(r_cal["ny"]) * h_mm
        z_mm = np.arange(r_cal["nz"]) * h_mm
        bw_err = 100.0 * abs(r_cal["bw_mm"] - c["Exp_BW"]) / c["Exp_BW"]
        bh_err = 100.0 * abs(r_cal["bh_mm"] - c["Exp_BH"]) / c["Exp_BH"]

        fig_i, axes_i = plt.subplots(1, 3, figsize=(10.2, 3.25), constrained_layout=True)
        T_xz = np.where(r_cal["a_xz"] > 0.3, r_cal["T_xz"], np.nan).T
        im1 = axes_i[0].pcolormesh(x_mm, z_mm, T_xz, cmap="inferno", vmin=300, vmax=2600, shading="auto")
        axes_i[0].contour(x_mm, z_mm, r_cal["a_xz"].T, levels=[0.5], colors="cyan", linewidths=1.3)
        axes_i[0].contour(x_mm, z_mm, r_cal["T_xz"].T, levels=[ss316l.T_liquidus], colors="lime", linewidths=0.9, linestyles="--")
        axes_i[0].axvline(r_cal["tx_mm"], color="white", ls=":", lw=1.0)
        axes_i[0].set_facecolor("#0f172a")
        axes_i[0].set_title(f"(a) Centerline (t={c['t_end']:.2f} s)")
        axes_i[0].set_xlabel("$x$ (mm)"); axes_i[0].set_ylabel("$z$ (mm)")
        fig_i.colorbar(im1, ax=axes_i[0], pad=0.02, label="$T$ (K)")

        T_yz = np.vstack([np.where(r_cal["a_yz_half"] > 0.3, r_cal["T_yz_half"], np.nan)[::-1],
                          np.where(r_cal["a_yz_half"] > 0.3, r_cal["T_yz_half"], np.nan)])
        a_yz = np.vstack([r_cal["a_yz_half"][::-1], r_cal["a_yz_half"]])
        y_sym = np.concatenate([-y_mm[::-1], y_mm])
        axes_i[1].pcolormesh(y_sym, z_mm, T_yz.T, cmap="inferno", vmin=300, vmax=2600, shading="auto")
        axes_i[1].contour(y_sym, z_mm, a_yz.T, levels=[0.5], colors="cyan", linewidths=1.4)
        y_exp = np.linspace(-c["Exp_BW"] / 2, c["Exp_BW"] / 2, 100)
        z_exp = ks * h_mm + c["Exp_BH"] * (1.0 - (2.0 * y_exp / c["Exp_BW"]) ** 2)
        axes_i[1].plot(y_exp, z_exp, color="#facc15", ls="--", lw=1.7, label=f"Exp ({c['Exp_BW']:.2f}x{c['Exp_BH']:.2f})")
        axes_i[1].axhline(ks * h_mm, color="#94a3b8", ls=":", lw=0.9)
        axes_i[1].set_facecolor("#0f172a")
        axes_i[1].set_title(f"(b) Section | Err={bw_err:.1f}%/{bh_err:.1f}%")
        axes_i[1].set_xlabel("$y$ (mm)"); axes_i[1].set_ylabel("$z$ (mm)")
        axes_i[1].legend(loc="upper right", fontsize=6.6, frameon=True)

        h_prof = r_cal["a_xz"][:, ks:].sum(axis=1) * h_mm
        T_surf = r_cal["T_xz"].max(axis=1)
        l1, = axes_i[2].plot(x_mm, h_prof, color="#1d4ed8", lw=1.8, label="CFD BH (mm)")
        l2 = axes_i[2].axhline(c["Exp_BH"], color="#dc2626", ls="--", lw=1.3, label=f"Exp BH={c['Exp_BH']:.2f}")
        axes_i[2].set_xlabel("$x$ (mm)"); axes_i[2].set_ylabel("BH (mm)", color="#1d4ed8")
        axes_i[2].set_ylim(0, max(h_prof.max(), c["Exp_BH"]) * 1.32)
        ax2r = axes_i[2].twinx()
        l3, = ax2r.plot(x_mm, T_surf, color="#ea580c", ls="-.", lw=1.3, label="$T_{\\max}$ (K)")
        ax2r.set_ylabel("$T$ (K)", color="#ea580c"); ax2r.spines["top"].set_visible(False)
        ax2r.set_ylim(250, T_surf.max() * 1.15)
        axes_i[2].set_title("(c) Longitudinal Profile")
        axes_i[2].legend([l1, l2, l3], [l1.get_label(), l2.get_label(), l3.get_label()], loc="upper left", fontsize=6.4, frameon=True)
        save_fig_600dpi(fig_i, os.path.join(fig_dir, f"Figure_04_{idx+1}_SS316L_CFD_{tag}.png"))

        # Individual transient GIF
        c_frames = []
        for t_cur, T_snap, a_snap, tx_cur in r_cal["snaps"]:
            fig_a, ax_a = plt.subplots(figsize=(7.6, 3.4), constrained_layout=True)
            im_a = ax_a.pcolormesh(x_mm, z_mm, np.where(a_snap > 0.3, T_snap, np.nan).T, cmap="inferno", vmin=300, vmax=2600, shading="auto")
            ax_a.contour(x_mm, z_mm, a_snap.T, levels=[0.5], colors="cyan", linewidths=1.5)
            if T_snap.max() > ss316l.T_liquidus:
                ax_a.contour(x_mm, z_mm, T_snap.T, levels=[ss316l.T_liquidus], colors="lime", linewidths=1.0, linestyles="--")
            ax_a.axvline(tx_cur, color="white", ls=":", lw=1.1)
            ax_a.set_facecolor("#0f172a")
            ax_a.set_title(f"{c['Case']} | t={t_cur:.2f} s | Tmax={T_snap.max():.0f} K | Torch x={tx_cur:.1f} mm")
            ax_a.set_xlabel("$x$ (mm)"); ax_a.set_ylabel("$z$ (mm)")
            fig_a.colorbar(im_a, ax=ax_a, pad=0.02, label="$T$ (K)")
            c_frames.append(fig_to_pil(fig_a, dpi=140))
        save_gif(c_frames, os.path.join(anim_dir, f"Animation_04_{idx+1}_SS316L_CFD_{tag}.gif"), duration_ms=280)

    # Composite Figure 4 for Manuscript: Cross-sections C1-C4 + Blind vs Calibrated Error Bars
    fig = plt.figure(figsize=(8.6, 5.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.15, 1.0])
    top_ax4 = []
    for idx, (tag, bundle) in enumerate(cfd_results.items()):
        ax = fig.add_subplot(gs[0, idx])
        top_ax4.append(ax)
        c = bundle["meta"]; r_cal = bundle["calib"]
        h_mm = r_cal["h_mm"]; ks = r_cal["ks"]
        y_mm = np.arange(r_cal["ny"]) * h_mm; z_mm = np.arange(r_cal["nz"]) * h_mm
        T_yz = np.vstack([np.where(r_cal["a_yz_half"] > 0.3, r_cal["T_yz_half"], np.nan)[::-1],
                          np.where(r_cal["a_yz_half"] > 0.3, r_cal["T_yz_half"], np.nan)])
        a_yz = np.vstack([r_cal["a_yz_half"][::-1], r_cal["a_yz_half"]])
        y_sym = np.concatenate([-y_mm[::-1], y_mm])
        im = ax.pcolormesh(y_sym, z_mm, T_yz.T, cmap="inferno", vmin=300, vmax=2600, shading="auto")
        ax.contour(y_sym, z_mm, a_yz.T, levels=[0.5], colors="cyan", linewidths=1.3)
        y_exp = np.linspace(-c["Exp_BW"] / 2, c["Exp_BW"] / 2, 100)
        z_exp = ks * h_mm + c["Exp_BH"] * (1.0 - (2.0 * y_exp / c["Exp_BW"]) ** 2)
        ax.plot(y_exp, z_exp, color="#facc15", ls="--", lw=1.6, label="Exp.")
        ax.axhline(ks * h_mm, color="#94a3b8", ls=":", lw=0.8)
        ax.set_facecolor("#0f172a")
        ax.set_title(f"({chr(97+idx)}) {tag.split('_')[0]} (Run #{c['Run']})", fontsize=8.4)
        ax.set_xlabel("$y$ (mm)")
        if idx == 0:
            ax.set_ylabel("$z$ (mm)")
            ax.legend(loc="upper right", fontsize=6.2, frameon=True)
    fig.colorbar(im, ax=top_ax4, shrink=0.90, pad=0.015, label="$T$ (K)")

    # Bottom-left: BW Error Blind vs Regime-Calibrated; Bottom-right: BH Error Blind vs Regime-Calibrated
    ax_bw = fig.add_subplot(gs[1, :2])
    ax_bh = fig.add_subplot(gs[1, 2:])
    c_tags = ["C1\n(122A)", "C2*\n(184A)", "C3\n(243A)", "C4\n(240A)"]
    blind_rows = df_cfd[df_cfd["Protocol"].isin(["Blind Fixed-C2", "Calibration Anchor (C2)"])].reset_index(drop=True)
    calib_rows = df_cfd[df_cfd["Protocol"] == "Regime-Calibrated"].reset_index(drop=True)
    xc = np.arange(4); wc = 0.34
    for ax_p, col, tit in [(ax_bw, "BW Err (%)", "(e) Bead Width Error: Blind vs. Calibrated"),
                           (ax_bh, "BH Err (%)", "(f) Bead Height Error: Blind vs. Calibrated")]:
        b1 = ax_p.bar(xc - wc / 2, blind_rows[col], width=wc, color="#94a3b8", edgecolor="#0f172a", lw=0.5, label="Blind Fixed-C2 (*Anchor)")
        b2 = ax_p.bar(xc + wc / 2, calib_rows[col], width=wc, color="#1d4ed8", edgecolor="#0f172a", lw=0.5, label="Regime-Calibrated")
        ax_p.axhline(5.0, color="#dc2626", ls="--", lw=1.0, label="5% Target")
        ax_p.set_xticks(xc); ax_p.set_xticklabels(c_tags, fontsize=7.6)
        ax_p.set_ylim(0, max(blind_rows[col].max(), calib_rows[col].max()) * 1.44)
        ax_p.set_ylabel("Relative Error (%)"); ax_p.set_title(tit, fontsize=8.6)
        for grp in (b1, b2):
            for b in grp:
                ax_p.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.45, f"{b.get_height():.1f}", ha="center", fontsize=6.6, fontweight="bold")
        ax_p.legend(loc="upper right", fontsize=6.4, frameon=True)
    save_fig_600dpi(fig, os.path.join(fig_dir, "Fig_04_CFD_Regime_Validation_C1_to_C4.png"))

    # ==========================================================================
    # FIGURE 5: Pure OpenWAAM Mass-Conserving BeadModel Parity & LOOCV (N=109)
    # ==========================================================================
    preds = ana_res["predictions"]
    df_sum = ana_res["df_summary"]
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.35), constrained_layout=True)

    xs = np.linspace(4.8, 11.6, 100)
    axes[0].fill_between(xs, xs * 0.95, xs * 1.05, color="#cbd5e1", alpha=0.45, label="$\\pm 5\\%$ Band")
    axes[0].plot(xs, xs, "k-", lw=1.0)
    axes[0].scatter(preds["y_bw_di"], preds["bw_loo_di"], c="#1d4ed8", s=24, alpha=0.82, edgecolors="#0f172a", lw=0.3, label="Di 2024 LOOCV (4.3%)")
    axes[0].scatter(preds["y_bw_ch"], preds["bw_loo_ch"], c="#dc2626", marker="s", s=28, alpha=0.88, edgecolors="#0f172a", lw=0.3, label="Chaudhari 2022 LOOCV (6.7%)")
    axes[0].scatter(preds["y_bw_vg"], preds["bw_loo_vg"], c="#d97706", marker="D", s=28, alpha=0.90, edgecolors="#0f172a", lw=0.3, label="Vaghasia 2025 LOOCV (2.2%)*")
    axes[0].set_title("(a) Out-of-Sample LOOCV BW Parity")
    axes[0].set_xlabel("Experimental BW (mm)"); axes[0].set_ylabel("Predicted BW (mm)")
    axes[0].legend(loc="upper left", fontsize=6.2, frameon=True)

    xs2 = np.linspace(1.5, 6.4, 100)
    axes[1].fill_between(xs2, xs2 * 0.95, xs2 * 1.05, color="#cbd5e1", alpha=0.45, label="$\\pm 5\\%$ Band")
    axes[1].plot(xs2, xs2, "k-", lw=1.0)
    axes[1].scatter(preds["y_bh_di"], preds["bh_loo_di"], c="#1d4ed8", s=24, alpha=0.82, edgecolors="#0f172a", lw=0.3, label="Di 2024 LOOCV (6.3%)")
    axes[1].scatter(preds["y_bh_ch"], preds["bh_loo_ch"], c="#dc2626", marker="s", s=28, alpha=0.88, edgecolors="#0f172a", lw=0.3, label="Chaudhari 2022 LOOCV (5.0%)")
    axes[1].scatter(preds["y_bh_vg"], preds["bh_loo_vg"], c="#d97706", marker="D", s=28, alpha=0.90, edgecolors="#0f172a", lw=0.3, label="Vaghasia 2025 LOOCV (5.8%)*")
    axes[1].set_title("(b) Out-of-Sample LOOCV BH Parity")
    axes[1].set_xlabel("Experimental BH (mm)"); axes[1].set_ylabel("Predicted BH (mm)")
    axes[1].legend(loc="upper left", fontsize=6.2, frameon=True)

    # Bar comparison: Default AR=3.5 vs Const-AR vs Full Calib vs LOOCV on Di 2024 + Unified N=100
    def _get_mape(ds, tgt, mod, ev):
        m = (df_sum["Dataset"] == ds) & (df_sum["Target"] == tgt) & (df_sum["Model"].str.contains(mod, regex=False)) & (df_sum["Eval"] == ev)
        return float(df_sum.loc[m, "MAPE (%)"].iloc[0])

    cats = ["Di\nDefault\n(3.5)", "Di\nConst\n(2.64)", "Di\nCalib\nLOOCV", "Ch.\nCalib\nLOOCV", "Unified\nN=100\nLOOCV"]
    bw_m = [
        _get_mape("Di et al. (2024) [N=85]", "BW", "OpenWAAM Default", "Full"),
        _get_mape("Di et al. (2024) [N=85]", "BW", "Constant-AR", "Full"),
        _get_mape("Di et al. (2024) [N=85]", "BW", "Calibrated Mass-Conserving", "LOOCV"),
        _get_mape("Chaudhari et al. (2022) [N=15]", "BW", "Calibrated Mass-Conserving", "LOOCV"),
        _get_mape("Unified Mass-Conserving [N=100]", "BW", "Unified", "LOOCV"),
    ]
    bh_m = [
        _get_mape("Di et al. (2024) [N=85]", "BH", "OpenWAAM Default", "Full"),
        _get_mape("Di et al. (2024) [N=85]", "BH", "Constant-AR", "Full"),
        _get_mape("Di et al. (2024) [N=85]", "BH", "Calibrated Mass-Conserving", "LOOCV"),
        _get_mape("Chaudhari et al. (2022) [N=15]", "BH", "Calibrated Mass-Conserving", "LOOCV"),
        _get_mape("Unified Mass-Conserving [N=100]", "BH", "Unified", "LOOCV"),
    ]
    xb = np.arange(len(cats)); wb = 0.35
    b1 = axes[2].bar(xb - wb / 2, bw_m, width=wb, color="#1d4ed8", edgecolor="#0f172a", lw=0.45, label="BW MAPE (%)")
    b2 = axes[2].bar(xb + wb / 2, bh_m, width=wb, color="#dc2626", edgecolor="#0f172a", lw=0.45, label="BH MAPE (%)")
    axes[2].set_xticks(xb); axes[2].set_xticklabels(cats, fontsize=6.4)
    axes[2].set_ylim(0, max(max(bw_m), max(bh_m)) * 1.24)
    axes[2].set_ylabel("MAPE (%)"); axes[2].set_title("(c) Baseline vs. Calibrated LOOCV")
    for grp in (b1, b2):
        for b in grp:
            axes[2].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3, f"{b.get_height():.1f}", ha="center", fontsize=6.2, fontweight="bold")
    axes[2].legend(loc="upper right", fontsize=6.5, frameon=True)
    save_fig_600dpi(fig, os.path.join(fig_dir, "Fig_05_Analytical_BeadModel_Validation_N109.png"))

    # ==========================================================================
    # FIGURE 6 + INDIVIDUAL PART PLOTS & 3D DEPOSITION GIFS (P1-P5)
    # ==========================================================================
    part_fields = part_res["part_fields"]
    df_parts = part_res["df_parts"]
    df_defects = part_res["df_defects"]

    for idx, (ptag, pf) in enumerate(part_fields.items()):
        born = pf["born"]; Tp = pf["Tp"]; t_act = pf["t_act"]; ip_temps = pf["ip_temps"]; rec = pf["rec"]
        X, Y, Z = np.meshgrid(pf["x_mm"], pf["y_mm"], pf["z_mm"], indexing="ij")
        mask = born & (Z > 0.0)
        tmax_v = max(2800.0, float(np.nanmax(Tp[mask])) + 50.0)

        fig_p = plt.figure(figsize=(10.2, 3.3), constrained_layout=True)
        ax1 = fig_p.add_subplot(1, 3, 1, projection="3d")
        sc = ax1.scatter(X[mask], Y[mask], Z[mask], c=Tp[mask], cmap="inferno", vmin=1000, vmax=tmax_v, s=11, alpha=0.88, depthshade=False)
        fig_p.colorbar(sc, ax=ax1, shrink=0.7, pad=0.14, label="Peak $T$ (K)")
        ax1.set_title(f"(a) {pf['pname']} Peak $T$", pad=6)
        ax1.set_xlabel("$x$ (mm)", labelpad=5); ax1.set_ylabel("$y$ (mm)", labelpad=5); ax1.set_zlabel("$z$ (mm)", labelpad=5)
        ax1.view_init(elev=25, azim=38)

        ax2 = fig_p.add_subplot(1, 3, 2)
        lyrs = sorted(ip_temps.keys()); ip_vals = [ip_temps[l] for l in lyrs]
        ax2.plot([l + 1 for l in lyrs], ip_vals, "o-", color="#dc2626", lw=1.9, ms=6)
        ax2.set_xticks([l + 1 for l in lyrs]); ax2.set_ylim(min(ip_vals) * 0.90, max(ip_vals) * 1.12)
        for li, vi in zip([l + 1 for l in lyrs], ip_vals):
            ax2.annotate(f"{vi:.0f} K", (li, vi), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.2, fontweight="bold")
        ax2.set_title("(b) Interpass Temperature Buildup")
        ax2.set_xlabel("Layer Number"); ax2.set_ylabel("Interpass $T$ (K)")

        ax3 = fig_p.add_subplot(1, 3, 3)
        drow = pf["defect"]
        dlbls = ["Lack of\nFusion", "Vapor-\nisation", "Melt\nResidence", "Slow\nCooling", "Time\nCritical"]
        dvals = [drow["LoF Frac (%)"], drow["Vapor Frac (%)"], drow["Melt Res Frac (%)"], drow["Slow Cool Frac (%)"], drow["Time Crit Frac (%)"]]
        bcols = ["#1d4ed8", "#dc2626", "#f59e0b", "#0891b2", "#7c3aed"]
        bars = ax3.bar(dlbls, dvals, color=bcols, edgecolor="#0f172a", lw=0.45)
        ax3.set_ylim(0, max(max(dvals) * 1.28, 5.0))
        ax3.set_title(f"(c) Defect Risk Share (Score={drow['Composite Score']:.3f})")
        ax3.set_ylabel("Flagged Part Voxels (%)")
        for b in bars:
            ax3.text(b.get_x() + b.get_width() / 2, b.get_height() + max(max(dvals) * 0.03, 0.12),
                     f"{b.get_height():.1f}%", ha="center", fontsize=6.8, fontweight="bold")
        save_fig_600dpi(fig_p, os.path.join(fig_dir, f"Figure_06_{idx+1}_SS316L_{ptag}.png"))

        # 3D Deposition Animation GIF
        p_frames = []
        t_max_p = float(np.nanmax(t_act[mask]))
        for step in range(1, 8):
            frac = step / 7.0; t_cut = frac * t_max_p; m_step = mask & (t_act <= t_cut)
            fig_g = plt.figure(figsize=(6.4, 4.3), constrained_layout=True)
            ax_g = fig_g.add_subplot(111, projection="3d")
            if m_step.any():
                sc_p = ax_g.scatter(X[m_step], Y[m_step], Z[m_step], c=Tp[m_step], cmap="inferno", vmin=1000, vmax=tmax_v, s=14, alpha=0.9, depthshade=False)
                fig_g.colorbar(sc_p, ax=ax_g, shrink=0.7, pad=0.14, label="Peak $T$ (K)")
            ax_g.set_xlim(X[mask].min() - 2, X[mask].max() + 2)
            ax_g.set_ylim(Y[mask].min() - 2, Y[mask].max() + 2)
            ax_g.set_zlim(0, Z[mask].max() + 2)
            ax_g.set_title(f"SS316L {pf['pname']} | {int(frac*100)}% (t={t_cut:.1f} s)", fontsize=9.6, fontweight="bold")
            ax_g.set_xlabel("$x$ (mm)", labelpad=6); ax_g.set_ylabel("$y$ (mm)", labelpad=6); ax_g.set_zlabel("$z$ (mm)", labelpad=6)
            ax_g.view_init(elev=25, azim=25 + step * 12)
            p_frames.append(fig_to_pil(fig_g, dpi=135))
        save_gif(p_frames, os.path.join(anim_dir, f"Animation_06_{idx+1}_SS316L_{ptag}.gif"), duration_ms=300)

    # Composite Figure 6 for Manuscript: 4 representative 3D parts (top) + Interpass & Defects & Distortion (bottom)
    fig = plt.figure(figsize=(8.8, 5.8), constrained_layout=True)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.15, 1.0])
    rep_tags = ["P1_ThinWall", "P2_Cylinder", "P4_BellNozzle", "P5_Impeller"]
    top_ax6 = []
    for idx, ptag in enumerate(rep_tags):
        pf = part_fields[ptag]
        born = pf["born"]; Tp = pf["Tp"]
        X, Y, Z = np.meshgrid(pf["x_mm"], pf["y_mm"], pf["z_mm"], indexing="ij")
        mask = born & (Z > 0.0)
        ax = fig.add_subplot(gs[0, idx], projection="3d")
        top_ax6.append(ax)
        sc = ax.scatter(X[mask], Y[mask], Z[mask], c=Tp[mask], cmap="inferno", vmin=1000, vmax=3000, s=6, alpha=0.88, depthshade=False)
        ax.set_title(f"({chr(97+idx)}) {pf['pname']}", fontsize=8.0, pad=2)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
        ax.view_init(elev=26, azim=38)
    fig.colorbar(sc, ax=top_ax6, shrink=0.86, pad=0.015, label="$T_{\\mathrm{peak}}$ (K)")

    ax_ip = fig.add_subplot(gs[1, :2])
    p_cols = ["#1d4ed8", "#059669", "#7c3aed", "#ea580c", "#dc2626"]
    for idx, (ptag, pf) in enumerate(part_fields.items()):
        lyrs = sorted(pf["ip_temps"].keys())
        ax_ip.plot([l + 1 for l in lyrs], [pf["ip_temps"][l] for l in lyrs], "o-", color=p_cols[idx], lw=1.6, ms=4.5, label=pf["pname"])
    ax_ip.set_xticks([1, 2, 3, 4, 5])
    ax_ip.set_ylim(260, 1260)
    ax_ip.set_xlabel("Layer Number"); ax_ip.set_ylabel("Interpass Temperature (K)")
    ax_ip.set_title("(e) Interpass Thermal Accumulation (P1-P5)", fontsize=8.6)
    ax_ip.legend(loc="upper left", fontsize=6.2, frameon=True, ncol=2)

    ax_dc = fig.add_subplot(gs[1, 2:])
    xp = np.arange(len(df_parts)); wp = 0.35
    b1 = ax_dc.bar(xp - wp / 2, df_parts["Max Disp (mm)"], width=wp, color="#1d4ed8", edgecolor="#0f172a", lw=0.45, label="Max Disp (mm)")
    ax_dc.set_xticks(xp); ax_dc.set_xticklabels(["P1", "P2", "P3", "P4", "P5"], fontsize=7.8)
    ax_dc.set_ylabel("Max Displacement (mm)", color="#1d4ed8")
    ax_dc.set_ylim(0, df_parts["Max Disp (mm)"].max() * 1.32)
    ax_dc2 = ax_dc.twinx()
    b2 = ax_dc2.bar(xp + wp / 2, df_defects["Composite Score"], width=wp, color="#dc2626", edgecolor="#0f172a", lw=0.45, label="Defect Score")
    ax_dc2.set_ylabel("Composite Defect Risk Score", color="#dc2626")
    ax_dc2.set_ylim(0, max(df_defects["Composite Score"].max() * 1.32, 0.10))
    ax_dc2.spines["top"].set_visible(False)
    ax_dc.set_title("(f) Distortion vs. Defect Risk (P1-P5)", fontsize=8.6)
    h1d, lb1d = ax_dc.get_legend_handles_labels(); h2d, lb2d = ax_dc2.get_legend_handles_labels()
    ax_dc.legend(h1d + h2d, lb1d + lb2d, loc="upper left", fontsize=6.4, frameon=True)
    save_fig_600dpi(fig, os.path.join(fig_dir, "Fig_06_MultiPart_SS316L_Components.png"))

    # ==========================================================================
    # FIGURE 7 + INDIVIDUAL UNKNOWN BENCHMARK PLOTS & GIFS (U1-U3)
    # ==========================================================================
    unk_results = cfd_res["unk_results"]
    df_unknown = cfd_res["df_unknown"]
    loocv_bw_err = 1.96 * ana_res["coeffs"]["di_loocv_bw_rmse"]
    loocv_bh_err = 1.96 * ana_res["coeffs"]["di_loocv_bh_rmse"]

    for idx, (tag, ub) in enumerate(unk_results.items()):
        uc = ub["meta"]; ru = ub["cfd"]
        h_mm = ru["h_mm"]; ks = ru["ks"]
        x_mm = np.arange(ru["nx"]) * h_mm; y_mm = np.arange(ru["ny"]) * h_mm; z_mm = np.arange(ru["nz"]) * h_mm

        fig_u, axes_u = plt.subplots(1, 3, figsize=(10.2, 3.25), constrained_layout=True)
        T_xz = np.where(ru["a_xz"] > 0.3, ru["T_xz"], np.nan).T
        im1 = axes_u[0].pcolormesh(x_mm, z_mm, T_xz, cmap="inferno", vmin=300, vmax=2600, shading="auto")
        axes_u[0].contour(x_mm, z_mm, ru["a_xz"].T, levels=[0.5], colors="cyan", linewidths=1.3)
        axes_u[0].contour(x_mm, z_mm, ru["T_xz"].T, levels=[ss316l.T_liquidus], colors="lime", linewidths=0.9, linestyles="--")
        axes_u[0].axvline(ru["tx_mm"], color="white", ls=":", lw=1.0)
        axes_u[0].set_facecolor("#0f172a")
        axes_u[0].set_title(f"(a) {tag.split('_')[0]} Thermal (t={uc['t_end']:.2f} s)")
        axes_u[0].set_xlabel("$x$ (mm)"); axes_u[0].set_ylabel("$z$ (mm)")
        fig_u.colorbar(im1, ax=axes_u[0], pad=0.02, label="$T$ (K)")

        T_yz = np.vstack([np.where(ru["a_yz_half"] > 0.3, ru["T_yz_half"], np.nan)[::-1],
                          np.where(ru["a_yz_half"] > 0.3, ru["T_yz_half"], np.nan)])
        a_yz = np.vstack([ru["a_yz_half"][::-1], ru["a_yz_half"]])
        y_sym = np.concatenate([-y_mm[::-1], y_mm])
        axes_u[1].pcolormesh(y_sym, z_mm, T_yz.T, cmap="inferno", vmin=300, vmax=2600, shading="auto")
        axes_u[1].contour(y_sym, z_mm, a_yz.T, levels=[0.5], colors="cyan", linewidths=1.4)
        y_ow = np.linspace(-ub["bm_bw"] / 2, ub["bm_bw"] / 2, 100)
        z_ow = ks * h_mm + ub["bm_bh"] * (1.0 - (2.0 * y_ow / ub["bm_bw"]) ** 2)
        axes_u[1].plot(y_ow, z_ow, color="#facc15", ls="--", lw=1.6, label=f"BeadModel ({ub['bm_bw']:.2f}x{ub['bm_bh']:.2f})")
        axes_u[1].axhline(ks * h_mm, color="#94a3b8", ls=":", lw=0.9)
        axes_u[1].set_facecolor("#0f172a")
        axes_u[1].set_title(f"(b) CFD={ru['bw_mm']:.2f}x{ru['bh_mm']:.2f} mm")
        axes_u[1].set_xlabel("$y$ (mm)"); axes_u[1].set_ylabel("$z$ (mm)")
        axes_u[1].legend(loc="upper right", fontsize=6.4, frameon=True)

        h_prof = ru["a_xz"][:, ks:].sum(axis=1) * h_mm
        T_surf = ru["T_xz"].max(axis=1)
        l1, = axes_u[2].plot(x_mm, h_prof, color="#1d4ed8", lw=1.8, label=f"CFD BH ({ru['bh_mm']:.2f} mm)")
        l2 = axes_u[2].axhline(ub["bm_bh"], color="#dc2626", ls="--", lw=1.3, label=f"BeadModel BH ({ub['bm_bh']:.2f} mm)")
        axes_u[2].set_xlabel("$x$ (mm)"); axes_u[2].set_ylabel("BH (mm)", color="#1d4ed8")
        axes_u[2].set_ylim(0, max(h_prof.max(), ub["bm_bh"]) * 1.32)
        ax2r = axes_u[2].twinx()
        l3, = ax2r.plot(x_mm, T_surf, color="#ea580c", ls="-.", lw=1.3, label="$T_{\\max}$ (K)")
        ax2r.set_ylabel("$T$ (K)", color="#ea580c"); ax2r.spines["top"].set_visible(False)
        ax2r.set_ylim(250, T_surf.max() * 1.15)
        axes_u[2].set_title("(c) Longitudinal Profile")
        axes_u[2].legend([l1, l2, l3], [l1.get_label(), l2.get_label(), l3.get_label()], loc="upper left", fontsize=6.4, frameon=True)
        save_fig_600dpi(fig_u, os.path.join(fig_dir, f"Figure_07_{idx+1}_Unknown_{tag}.png"))

        # Transient GIF
        u_frames = []
        for t_cur, T_snap, a_snap, tx_cur in ru["snaps"]:
            fig_a, ax_a = plt.subplots(figsize=(7.6, 3.4), constrained_layout=True)
            im_a = ax_a.pcolormesh(x_mm, z_mm, np.where(a_snap > 0.3, T_snap, np.nan).T, cmap="inferno", vmin=300, vmax=2600, shading="auto")
            ax_a.contour(x_mm, z_mm, a_snap.T, levels=[0.5], colors="cyan", linewidths=1.5)
            if T_snap.max() > ss316l.T_liquidus:
                ax_a.contour(x_mm, z_mm, T_snap.T, levels=[ss316l.T_liquidus], colors="lime", linewidths=1.0, linestyles="--")
            ax_a.axvline(tx_cur, color="white", ls=":", lw=1.1)
            ax_a.set_facecolor("#0f172a")
            ax_a.set_title(f"{uc['Case']} | t={t_cur:.2f} s | Tmax={T_snap.max():.0f} K | Torch x={tx_cur:.1f} mm")
            ax_a.set_xlabel("$x$ (mm)"); ax_a.set_ylabel("$z$ (mm)")
            fig_a.colorbar(im_a, ax=ax_a, pad=0.02, label="$T$ (K)")
            u_frames.append(fig_to_pil(fig_a, dpi=140))
        save_gif(u_frames, os.path.join(anim_dir, f"Animation_07_{idx+1}_Unknown_{tag}.gif"), duration_ms=280)

    # Composite Figure 7 for Manuscript: Top = U1-U3 Cross-Sections; Bottom = CFD vs BeadModel with uncertainty bands
    fig = plt.figure(figsize=(8.6, 5.5), constrained_layout=True)
    gs = fig.add_gridspec(2, 6, height_ratios=[1.1, 1.0])
    top_ax7 = []
    for idx, (tag, ub) in enumerate(unk_results.items()):
        ax = fig.add_subplot(gs[0, 2 * idx : 2 * idx + 2])
        top_ax7.append(ax)
        ru = ub["cfd"]; h_mm = ru["h_mm"]; ks = ru["ks"]
        y_mm = np.arange(ru["ny"]) * h_mm; z_mm = np.arange(ru["nz"]) * h_mm
        T_yz = np.vstack([np.where(ru["a_yz_half"] > 0.3, ru["T_yz_half"], np.nan)[::-1],
                          np.where(ru["a_yz_half"] > 0.3, ru["T_yz_half"], np.nan)])
        a_yz = np.vstack([ru["a_yz_half"][::-1], ru["a_yz_half"]])
        y_sym = np.concatenate([-y_mm[::-1], y_mm])
        im = ax.pcolormesh(y_sym, z_mm, T_yz.T, cmap="inferno", vmin=300, vmax=2600, shading="auto")
        ax.contour(y_sym, z_mm, a_yz.T, levels=[0.5], colors="cyan", linewidths=1.3)
        y_ow = np.linspace(-ub["bm_bw"] / 2, ub["bm_bw"] / 2, 100)
        z_ow = ks * h_mm + ub["bm_bh"] * (1.0 - (2.0 * y_ow / ub["bm_bw"]) ** 2)
        ax.plot(y_ow, z_ow, color="#facc15", ls="--", lw=1.5, label="BeadModel")
        ax.axhline(ks * h_mm, color="#94a3b8", ls=":", lw=0.8)
        ax.set_facecolor("#0f172a")
        ax.set_xticks([-5, 0, 5])
        ax.set_title(f"({chr(97+idx)}) {tag.split('_')[0]} Section", fontsize=8.4)
        ax.set_xlabel("$y$ (mm)")
        if idx == 0:
            ax.set_ylabel("$z$ (mm)")
            ax.legend(loc="upper right", fontsize=6.4, frameon=True)
    fig.colorbar(im, ax=top_ax7, shrink=0.90, pad=0.015, label="$T$ (K)")

    ax_ubw = fig.add_subplot(gs[1, :3])
    ax_ubh = fig.add_subplot(gs[1, 3:])
    xu = np.arange(len(df_unknown)); wu = 0.34
    u_lbl = ["U1\n(4.2/9.5)", "U2\n(6.5/9.0)", "U3\n(7.2/7.5)"]
    b1 = ax_ubw.bar(xu - wu / 2, df_unknown["3D CFD BW (mm)"], width=wu, yerr=df_unknown["CFD BW GCI Band (+-mm)"],
                    capsize=3, color="#1d4ed8", edgecolor="#0f172a", lw=0.5, label="3D CFD ($\\pm\\mathrm{GCI}_{21}$)")
    b2 = ax_ubw.bar(xu + wu / 2, df_unknown["BeadModel BW (mm)"], width=wu, yerr=loocv_bw_err,
                    capsize=3, color="#059669", edgecolor="#0f172a", lw=0.5, label="BeadModel ($\\pm 95\\%$ LOOCV)")
    ax_ubw.set_xticks(xu); ax_ubw.set_xticklabels(u_lbl, fontsize=7.6)
    ax_ubw.set_ylim(0, df_unknown["3D CFD BW (mm)"].max() * 1.32)
    ax_ubw.set_ylabel("Predicted BW (mm)"); ax_ubw.set_title("(d) Validation BW Benchmark (U1-U3)")
    ax_ubw.legend(loc="upper left", fontsize=6.4, frameon=True)

    b3 = ax_ubh.bar(xu - wu / 2, df_unknown["3D CFD BH (mm)"], width=wu, yerr=df_unknown["CFD BH GCI Band (+-mm)"],
                    capsize=3, color="#1d4ed8", edgecolor="#0f172a", lw=0.5, label="3D CFD ($\\pm\\mathrm{GCI}_{21}$)")
    b4 = ax_ubh.bar(xu + wu / 2, df_unknown["BeadModel BH (mm)"], width=wu, yerr=loocv_bh_err,
                    capsize=3, color="#059669", edgecolor="#0f172a", lw=0.5, label="BeadModel ($\\pm 95\\%$ LOOCV)")
    ax_ubh.set_xticks(xu); ax_ubh.set_xticklabels(u_lbl, fontsize=7.6)
    ax_ubh.set_ylim(0, df_unknown["3D CFD BH (mm)"].max() * 1.32)
    ax_ubh.set_ylabel("Predicted BH (mm)"); ax_ubh.set_title("(e) Validation BH Benchmark (U1-U3)")
    ax_ubh.legend(loc="upper left", fontsize=6.4, frameon=True)
    save_fig_600dpi(fig, os.path.join(fig_dir, "Fig_07_Unknown_Benchmarks_U1_to_U3.png"))
