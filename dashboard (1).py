"""
dashboard.py  —  BMS Simulation Dashboard
Generates a multi-panel matplotlib figure showing:
  - Pack voltage & current
  - Per-cell voltages + balancing events
  - SoC: coulomb counting vs EKF
  - Cell temperatures
  - Fault timeline
  - CAN message log (last 15)
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import numpy as np
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from bms_core import BMS

CELL_COLORS = ["#534AB7", "#1D9E75", "#D85A30", "#378ADD"]
FAULT_COLORS = {
    "OVERVOLTAGE":     "#E24B4A",
    "UNDERVOLTAGE":    "#EF9F27",
    "OVERCURRENT":     "#D85A30",
    "OVERTEMPERATURE": "#993C1D",
    "ISOLATION":       "#7F77DD",
}


def plot_dashboard(bms: "BMS", title: str = "BMS Simulation", save_path: str = None):
    h   = bms.history
    t   = np.array(h["time"])
    fig = plt.figure(figsize=(16, 11), facecolor="#0f0f0f")
    fig.suptitle(title, color="white", fontsize=14, fontweight="bold", y=0.98)

    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.48, wspace=0.35,
                           left=0.07, right=0.97, top=0.94, bottom=0.06)

    ax_pack   = fig.add_subplot(gs[0, 0])
    ax_curr   = fig.add_subplot(gs[0, 1])
    ax_cells  = fig.add_subplot(gs[0, 2])
    ax_soc    = fig.add_subplot(gs[1, 0:2])
    ax_ekf    = fig.add_subplot(gs[1, 2])
    ax_temp   = fig.add_subplot(gs[2, 0])
    ax_fault  = fig.add_subplot(gs[2, 1])
    ax_can    = fig.add_subplot(gs[2, 2])

    _style_axes(fig, [ax_pack, ax_curr, ax_cells, ax_soc,
                      ax_ekf, ax_temp, ax_fault, ax_can])

    # ── Pack voltage ─────────────────────────────────────────────────────
    ax_pack.plot(t, h["pack_voltage"], color="#9FE1CB", linewidth=1.4)
    ax_pack.set_title("Pack voltage", color="white", fontsize=10)
    ax_pack.set_ylabel("V", color="#888780", fontsize=9)
    ax_pack.set_xlabel("Time (s)", color="#888780", fontsize=9)
    _shade_faults(ax_pack, t, h["faults"])

    # ── Current ──────────────────────────────────────────────────────────
    curr = np.array(h["current"])
    ax_curr.fill_between(t, curr, 0,
                         where=curr >= 0, color="#D85A30", alpha=0.7, label="Discharge")
    ax_curr.fill_between(t, curr, 0,
                         where=curr < 0,  color="#378ADD", alpha=0.7, label="Charge")
    ax_curr.axhline(0, color="#444441", linewidth=0.5)
    ax_curr.set_title("Current", color="white", fontsize=10)
    ax_curr.set_ylabel("A", color="#888780", fontsize=9)
    ax_curr.set_xlabel("Time (s)", color="#888780", fontsize=9)
    ax_curr.legend(fontsize=8, facecolor="#1a1a1a", labelcolor="white",
                   framealpha=0.8, loc="upper right")

    # ── Cell voltages ────────────────────────────────────────────────────
    for i in range(4):
        ax_cells.plot(t, h["cell_voltages"][i],
                      color=CELL_COLORS[i], linewidth=1.2, label=f"Cell {i+1}")
    ax_cells.axhline(4.20, color="#E24B4A", linewidth=0.7, linestyle="--", alpha=0.7)
    ax_cells.axhline(2.80, color="#EF9F27", linewidth=0.7, linestyle="--", alpha=0.7)
    ax_cells.set_title("Cell voltages", color="white", fontsize=10)
    ax_cells.set_ylabel("V", color="#888780", fontsize=9)
    ax_cells.set_xlabel("Time (s)", color="#888780", fontsize=9)
    ax_cells.legend(fontsize=8, facecolor="#1a1a1a", labelcolor="white",
                    framealpha=0.8, loc="lower left")

    # Shade balancing periods
    for i in range(4):
        bal = np.array(h["balancing"][i], dtype=bool)
        ax_cells.fill_between(t, ax_cells.get_ylim()[0], ax_cells.get_ylim()[1],
                              where=bal, color=CELL_COLORS[i], alpha=0.08)

    # ── SoC: coulomb counting vs EKF ─────────────────────────────────────
    for i in range(4):
        ax_soc.plot(t, h["cell_socs"][i],
                    color=CELL_COLORS[i], linewidth=1.0, alpha=0.5,
                    linestyle="--", label=f"Cell {i+1} CC" if i == 0 else None)
        ax_soc.plot(t, h["cell_ekf_socs"][i],
                    color=CELL_COLORS[i], linewidth=1.4,
                    label=f"Cell {i+1} EKF" if i == 0 else None)
    ax_soc.plot(t, h["pack_soc"], color="white", linewidth=1.8,
                linestyle="-", label="Pack EKF")
    ax_soc.set_title("SoC — dashed=coulomb counting, solid=EKF", color="white", fontsize=10)
    ax_soc.set_ylabel("%", color="#888780", fontsize=9)
    ax_soc.set_xlabel("Time (s)", color="#888780", fontsize=9)
    ax_soc.legend(fontsize=8, facecolor="#1a1a1a", labelcolor="white",
                  framealpha=0.8, loc="upper right")

    # ── EKF vs CC error ──────────────────────────────────────────────────
    errors = [np.array(h["cell_ekf_socs"][i]) - np.array(h["cell_socs"][i])
              for i in range(4)]
    for i, e in enumerate(errors):
        ax_ekf.plot(t, e, color=CELL_COLORS[i], linewidth=1.0, label=f"Cell {i+1}")
    ax_ekf.axhline(0, color="#444441", linewidth=0.8)
    ax_ekf.set_title("EKF − CC correction (pp)", color="white", fontsize=10)
    ax_ekf.set_ylabel("Δ SoC (pp)", color="#888780", fontsize=9)
    ax_ekf.set_xlabel("Time (s)", color="#888780", fontsize=9)
    ax_ekf.legend(fontsize=8, facecolor="#1a1a1a", labelcolor="white", framealpha=0.8)

    # ── Temperatures ──────────────────────────────────────────────────────
    for i in range(4):
        ax_temp.plot(t, h["cell_temps"][i],
                     color=CELL_COLORS[i], linewidth=1.2, label=f"Cell {i+1}")
    ax_temp.axhline(OT_THRESH := 55.0, color="#E24B4A",
                    linewidth=0.7, linestyle="--", alpha=0.7)
    ax_temp.set_title("Cell temperatures", color="white", fontsize=10)
    ax_temp.set_ylabel("°C", color="#888780", fontsize=9)
    ax_temp.set_xlabel("Time (s)", color="#888780", fontsize=9)
    ax_temp.legend(fontsize=8, facecolor="#1a1a1a", labelcolor="white", framealpha=0.8)

    # ── Fault timeline ────────────────────────────────────────────────────
    fault_names = list(FAULT_COLORS.keys())
    for yi, fname in enumerate(fault_names):
        active = np.array([fname in fs for fs in h["faults"]], dtype=bool)
        if active.any():
            ax_fault.fill_between(t, yi - 0.4, yi + 0.4,
                                  where=active, color=FAULT_COLORS[fname], alpha=0.85)
    ax_fault.set_yticks(range(len(fault_names)))
    ax_fault.set_yticklabels(fault_names, color="white", fontsize=8)
    ax_fault.set_title("Fault timeline", color="white", fontsize=10)
    ax_fault.set_xlabel("Time (s)", color="#888780", fontsize=9)
    ax_fault.set_ylim(-0.6, len(fault_names) - 0.4)

    # ── CAN message log ───────────────────────────────────────────────────
    ax_can.axis("off")
    msgs = bms.can.recent(12)
    lines = ["  CAN bus — last messages\n"]
    for m in reversed(msgs[-8:]):
        first_val = next(iter(m.data.values()))
        lines.append(f"  [{m.msg_id:#05x}] {m.name:<14} t={m.timestamp:.0f}s")
        if isinstance(first_val, (int, float)):
            pairs = "  " + "  ".join(f"{k}={v}" for k, v in list(m.data.items())[:3])
            lines.append(pairs)
    ax_can.text(0.02, 0.95, "\n".join(lines), transform=ax_can.transAxes,
                color="#9FE1CB", fontsize=7.5, verticalalignment="top",
                fontfamily="monospace",
                bbox=dict(boxstyle="round,pad=0.5", facecolor="#111", edgecolor="#333"))
    ax_can.set_title("CAN message log", color="white", fontsize=10)

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        print(f"  Saved → {save_path}")
    else:
        plt.show()

    plt.close(fig)


def _style_axes(fig, axes):
    for ax in axes:
        ax.set_facecolor("#1a1a1a")
        ax.tick_params(colors="#888780", labelsize=8)
        for spine in ax.spines.values():
            spine.set_edgecolor("#333333")
        ax.grid(True, color="#2a2a2a", linewidth=0.5, alpha=0.8)


def _shade_faults(ax, t, faults_list):
    active = np.array([len(fs) > 0 for fs in faults_list], dtype=bool)
    if active.any():
        ylim = ax.get_ylim()
        ax.fill_between(t, ylim[0], ylim[1],
                        where=active, color="#E24B4A", alpha=0.15, label="Fault")
