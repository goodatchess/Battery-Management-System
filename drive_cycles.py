"""
drive_cycles.py  —  Current profiles for BMS simulation scenarios
Each function returns a list of (current_A, duration_s) tuples.
Positive = discharge, negative = charge.
"""

from typing import List, Tuple
import numpy as np


def urban_drive_cycle(seed: int = 0) -> List[Tuple[float, float]]:
    """
    Simulated urban EV drive cycle:
    acceleration bursts, cruise, regen braking, idle stops.
    """
    rng = np.random.default_rng(seed)
    segments = []

    for _ in range(8):  # 8 stop-and-go cycles
        # Acceleration  (15–25 A, 10–20 s)
        segments.append((rng.uniform(15, 25), rng.integers(10, 20)))
        # Cruise        (8–12 A, 20–40 s)
        segments.append((rng.uniform(8, 12), rng.integers(20, 40)))
        # Regen braking (-5 to -10 A, 5–10 s)
        segments.append((-rng.uniform(5, 10), rng.integers(5, 10)))
        # Stop / idle   (0.5 A, 5–15 s)
        segments.append((0.5, rng.integers(5, 15)))

    return segments


def constant_current_discharge(current: float = 10.0,
                                duration: float = 900.0) -> List[Tuple[float, float]]:
    """Simple CC discharge — useful for SoH capacity test."""
    return [(current, duration)]


def cc_cv_charge(cc_current: float = -10.0,
                 cv_voltage: float = 16.8,  # 4.2 V × 4 cells
                 dt: float = 1.0) -> List[Tuple[float, float]]:
    """
    Simulate CC–CV charge profile.
    CC phase at fixed current until near full, then taper.
    """
    segments = []
    # CC phase (~80% of charge time)
    segments.append((cc_current, 600))
    # CV taper (current decays exponentially)
    i = cc_current
    for _ in range(300):
        i *= 0.99
        segments.append((i, dt))
    return segments


def stress_test() -> List[Tuple[float, float]]:
    """
    High-current stress test — will trigger overcurrent fault.
    Good for demonstrating fault detection.
    """
    return [
        (10.0,  60),   # normal discharge
        (35.0,   5),   # overcurrent spike → fault
        (10.0,  30),   # resume after fault clear
        (-15.0, 120),  # fast charge
        (20.0,  60),   # discharge again
    ]


def balancing_demo() -> List[Tuple[float, float]]:
    """
    Long idle followed by discharge — shows balancing engaging
    when cells drift apart.
    """
    return [
        (0.2,  300),   # idle (cells drift slightly)
        (8.0,  600),   # discharge (imbalance visible)
        (0.2,  200),   # idle (balancing kicks in)
        (8.0,  400),   # discharge again (cells more balanced)
    ]


def expand_profile(profile: List[Tuple[float, float]],
                   dt: float = 1.0) -> List[float]:
    """
    Expand a [(current, duration)] profile into per-second current samples.
    """
    samples = []
    for current, duration in profile:
        steps = max(1, int(duration / dt))
        samples.extend([float(current)] * steps)
    return samples
