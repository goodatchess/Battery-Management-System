"""
main.py  —  BMS Simulator entry point
Runs four scenarios and saves dashboard plots.

Usage:
    python main.py

Outputs (saved to ./output/):
    urban_drive.png
    stress_test.png
    balancing_demo.png
    cc_cv_charge.png
    can_log.txt
"""

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from bms_core import BMS
from drive_cycles import (
    urban_drive_cycle, stress_test, balancing_demo,
    cc_cv_charge, expand_profile
)
from dashboard import plot_dashboard

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

DT = 1.0  # simulation timestep (seconds)


def run_scenario(name: str, profile_fn, initial_socs=None, **kwargs):
    print(f"\n{'='*55}")
    print(f"  Scenario: {name}")
    print(f"{'='*55}")

    bms     = BMS(initial_socs=initial_socs)
    profile = expand_profile(profile_fn(**kwargs), dt=DT)

    for step, current in enumerate(profile):
        bms.tick(current, dt=DT)
        if step % 100 == 0:
            print(bms.summary())

    print("\n── Final state ──")
    print(bms.summary())

    save_path = os.path.join(OUTPUT_DIR, f"{name.lower().replace(' ', '_')}.png")
    plot_dashboard(bms, title=name, save_path=save_path)
    return bms


def save_can_log(bms: BMS, path: str):
    with open(path, "w") as f:
        f.write("timestamp_s  msg_id  name                data\n")
        f.write("-" * 72 + "\n")
        for msg in bms.can.all_messages()[-200:]:
            f.write(f"{msg.timestamp:>10.1f}  {msg.msg_id:#06x}  "
                    f"{msg.name:<20}  {msg.data}\n")
    print(f"  CAN log saved → {path}")


if __name__ == "__main__":
    # ── 1. Urban drive cycle ──────────────────────────────────────────────
    bms_urban = run_scenario(
        "Urban drive cycle",
        urban_drive_cycle,
        initial_socs=[0.82, 0.80, 0.79, 0.81],
        seed=7,
    )

    # ── 2. Stress test (fault detection demo) ────────────────────────────
    run_scenario(
        "Stress test — fault detection",
        stress_test,
        initial_socs=[0.75, 0.73, 0.74, 0.72],
    )

    # ── 3. Balancing demo ─────────────────────────────────────────────────
    run_scenario(
        "Cell balancing demo",
        balancing_demo,
        initial_socs=[0.85, 0.78, 0.76, 0.80],
    )

    # ── 4. CC–CV charge ───────────────────────────────────────────────────
    bms_charge = run_scenario(
        "CC-CV charge",
        cc_cv_charge,
        initial_socs=[0.30, 0.28, 0.29, 0.31],
        cc_current=-12.0,
    )

    # ── Save CAN log from urban scenario ─────────────────────────────────
    save_can_log(bms_urban, os.path.join(OUTPUT_DIR, "can_log.txt"))

    print(f"\n  All outputs saved to: {OUTPUT_DIR}")
    print("  Done.")
