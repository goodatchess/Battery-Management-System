"""
bms_core.py  —  Battery Management System Simulator
Simulates a 4S Li-ion pack with:
  - Thevenin equivalent circuit cell model
  - SoC estimation: Coulomb counting, OCV lookup, Extended Kalman Filter
  - Passive cell balancing
  - Fault detection (OV, UV, OC, OT)
  - CAN-style message bus
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Optional
from enum import Enum, auto


# ── Constants ────────────────────────────────────────────────────────────────

NUM_CELLS       = 4
NOMINAL_CAP_AH  = 3.0          # Ah  per cell
NOMINAL_CAP_C   = NOMINAL_CAP_AH * 3600  # Coulombs

# Thevenin model parameters (NMC cell, 25°C)
R0              = 0.015         # Ω  internal DC resistance
R1              = 0.010         # Ω  diffusion resistance
C1              = 2500.0        # F  diffusion capacitance
TAU1            = R1 * C1       # s  time constant ~25s

# OCV–SoC lookup table (NMC, 0–100% in 5% steps)
OCV_SOC_TABLE = np.array([
    [0.00, 3.000], [0.05, 3.280], [0.10, 3.420], [0.15, 3.490],
    [0.20, 3.530], [0.25, 3.560], [0.30, 3.590], [0.35, 3.620],
    [0.40, 3.650], [0.45, 3.680], [0.50, 3.710], [0.55, 3.740],
    [0.60, 3.770], [0.65, 3.800], [0.70, 3.830], [0.75, 3.870],
    [0.80, 3.920], [0.85, 3.970], [0.90, 4.030], [0.95, 4.090],
    [1.00, 4.150],
])

# Fault thresholds
OV_THRESH       = 4.20          # V   overvoltage
UV_THRESH       = 2.80          # V   undervoltage
OC_THRESH       = 30.0          # A   overcurrent (absolute)
OT_THRESH       = 55.0          # °C  overtemperature
BALANCE_THRESH  = 0.020         # V   start balancing above this delta


# ── Enums ────────────────────────────────────────────────────────────────────

class FaultCode(Enum):
    NONE            = 0
    OVERVOLTAGE     = auto()
    UNDERVOLTAGE    = auto()
    OVERCURRENT     = auto()
    OVERTEMPERATURE = auto()
    ISOLATION       = auto()


class PackState(Enum):
    IDLE      = "IDLE"
    CHARGING  = "CHARGING"
    DISCHARGE = "DISCHARGE"
    FAULT     = "FAULT"
    BALANCING = "BALANCING"


# ── Cell Model ───────────────────────────────────────────────────────────────

@dataclass
class CellState:
    """Internal state of one Thevenin cell model."""
    soc:        float = 0.80        # 0–1
    v_rc:       float = 0.0         # V across RC branch
    temperature:float = 25.0        # °C
    capacity:   float = NOMINAL_CAP_C  # actual capacity (degrades with SoH)
    cycles:     float = 0.0         # weighted cycle counter

    # EKF state
    ekf_soc:    float = 0.80
    ekf_P:      float = 0.01        # error covariance


class CellModel:
    """
    Discrete-time Thevenin equivalent circuit model.
    State: [SoC, V_RC]
    Output: terminal voltage V_t
    """

    def __init__(self, initial_soc: float = 0.80, cell_id: int = 0):
        self.id    = cell_id
        self.state = CellState(soc=initial_soc, ekf_soc=initial_soc)
        # Add small spread so cells aren't perfectly matched
        rng = np.random.default_rng(seed=cell_id * 42)
        self.r0_actual = R0 * (1 + rng.uniform(-0.05, 0.05))
        self.soh       = 1.0 - rng.uniform(0.00, 0.03)  # 97–100% new
        self.state.capacity = NOMINAL_CAP_C * self.soh
        self.balancing = False

    @staticmethod
    def ocv(soc: float) -> float:
        """Interpolate OCV from lookup table."""
        soc = np.clip(soc, 0.0, 1.0)
        return float(np.interp(soc, OCV_SOC_TABLE[:, 0], OCV_SOC_TABLE[:, 1]))

    @staticmethod
    def soc_from_ocv(v: float) -> float:
        """Inverse OCV lookup."""
        v = np.clip(v, OCV_SOC_TABLE[0, 1], OCV_SOC_TABLE[-1, 1])
        return float(np.interp(v, OCV_SOC_TABLE[:, 1], OCV_SOC_TABLE[:, 0]))

    def step(self, current: float, dt: float) -> float:
        """
        Advance model by dt seconds with applied current (+ = discharge).
        Returns terminal voltage.
        """
        s = self.state

        # ── Coulomb counting ──────────────────────────────────────────────
        dsoc = -(current * dt) / s.capacity
        s.soc = np.clip(s.soc + dsoc, 0.0, 1.0)

        # ── RC branch dynamics  V_rc' = -V_rc/τ + I·R1 ───────────────────
        alpha = np.exp(-dt / TAU1)
        s.v_rc = alpha * s.v_rc + R1 * (1 - alpha) * current

        # ── Terminal voltage ──────────────────────────────────────────────
        v_ocv = self.ocv(s.soc)
        v_t   = v_ocv - self.r0_actual * current - s.v_rc

        # ── Balancing bleed (passive) ─────────────────────────────────────
        if self.balancing:
            bleed_current = v_t / 10.0  # 10 Ω bleed resistor
            dsoc_bleed    = -(bleed_current * dt) / s.capacity
            s.soc         = np.clip(s.soc + dsoc_bleed, 0.0, 1.0)
            v_t           = self.ocv(s.soc) - self.r0_actual * current - s.v_rc

        # ── Thermal model (simple Newton cooling) ────────────────────────
        p_heat = (self.r0_actual + R1) * current ** 2
        s.temperature += (p_heat * 0.5 - (s.temperature - 25.0) * 0.02) * dt

        # ── EKF SoC update ────────────────────────────────────────────────
        self._ekf_update(current, v_t, dt)

        return v_t

    def _ekf_update(self, current: float, v_meas: float, dt: float):
        """Linearised EKF on SoC (single state for clarity)."""
        s = self.state

        # Process noise Q, measurement noise R
        Q, R = 1e-6, 1e-4

        # Predict
        soc_pred = s.ekf_soc - (current * dt) / s.capacity
        P_pred   = s.ekf_P + Q

        # Jacobian of h(soc) = dOCV/dSoC (numerical)
        dsoc     = 1e-4
        H        = (self.ocv(soc_pred + dsoc) - self.ocv(soc_pred - dsoc)) / (2 * dsoc)

        # Innovation
        v_pred   = self.ocv(soc_pred) - self.r0_actual * current - s.v_rc
        innov    = v_meas - v_pred

        # Kalman gain
        S        = H * P_pred * H + R
        K        = P_pred * H / S

        # Update
        s.ekf_soc = np.clip(soc_pred + K * innov, 0.0, 1.0)
        s.ekf_P   = (1 - K * H) * P_pred

    @property
    def voltage(self) -> float:
        return self.ocv(self.state.soc) - self.state.v_rc

    @property
    def soc(self) -> float:
        return self.state.soc

    @property
    def ekf_soc(self) -> float:
        return self.state.ekf_soc

    @property
    def temperature(self) -> float:
        return self.state.temperature


# ── CAN Message Bus ──────────────────────────────────────────────────────────

@dataclass
class CANMessage:
    msg_id:    int
    name:      str
    data:      Dict
    timestamp: float = 0.0


class CANBus:
    """Minimal in-process CAN bus."""
    def __init__(self):
        self._log: List[CANMessage] = []

    def send(self, msg: CANMessage):
        self._log.append(msg)

    def recent(self, n: int = 20) -> List[CANMessage]:
        return self._log[-n:]

    def all_messages(self) -> List[CANMessage]:
        return list(self._log)


# ── BMS ──────────────────────────────────────────────────────────────────────

class BMS:
    """
    4S Battery Management System.
    Runs cell models, SoC/SoH estimation, balancing, fault detection,
    and publishes status on a simulated CAN bus.
    """

    def __init__(self, initial_socs: Optional[List[float]] = None):
        if initial_socs is None:
            initial_socs = [0.82, 0.80, 0.79, 0.81]  # slight imbalance

        self.cells     = [CellModel(soc, i) for i, soc in enumerate(initial_socs)]
        self.can       = CANBus()
        self.state     = PackState.IDLE
        self.faults:   List[FaultCode] = []
        self.time      = 0.0

        # Pack-level SoC (capacity-weighted average of EKF estimates)
        self._pack_soc = float(np.mean(initial_socs))

        # Isolation resistance (MΩ) — simulate slow degradation
        self._riso     = 10.0

        # History for plotting
        self.history: Dict[str, List] = {
            "time": [], "pack_voltage": [], "pack_soc": [],
            "cell_voltages": [[] for _ in range(NUM_CELLS)],
            "cell_socs":     [[] for _ in range(NUM_CELLS)],
            "cell_ekf_socs": [[] for _ in range(NUM_CELLS)],
            "cell_temps":    [[] for _ in range(NUM_CELLS)],
            "current": [], "state": [], "faults": [],
            "balancing": [[] for _ in range(NUM_CELLS)],
        }

    # ── Main tick ─────────────────────────────────────────────────────────

    def tick(self, current: float, dt: float = 1.0):
        """
        Advance simulation by dt seconds.
        current > 0  = discharging
        current < 0  = charging
        """
        self.time += dt

        # Step all cells
        voltages = [c.step(current, dt) for c in self.cells]

        # ── Fault detection ───────────────────────────────────────────────
        self.faults = self._detect_faults(voltages, current)

        # ── Pack SoC (weighted EKF average) ──────────────────────────────
        caps     = [c.state.capacity for c in self.cells]
        ekf_socs = [c.ekf_soc for c in self.cells]
        self._pack_soc = float(np.average(ekf_socs, weights=caps))

        # ── Cell balancing ────────────────────────────────────────────────
        self._run_balancing(voltages)

        # ── State machine ─────────────────────────────────────────────────
        if self.faults:
            self.state = PackState.FAULT
        elif any(c.balancing for c in self.cells):
            self.state = PackState.BALANCING
        elif current > 0.5:
            self.state = PackState.DISCHARGE
        elif current < -0.5:
            self.state = PackState.CHARGING
        else:
            self.state = PackState.IDLE

        # ── Isolation degradation ─────────────────────────────────────────
        self._riso = max(0.1, self._riso - 0.0001 * abs(current) * dt)
        if self._riso < 0.5 and FaultCode.ISOLATION not in self.faults:
            self.faults.append(FaultCode.ISOLATION)

        # ── CAN publish ───────────────────────────────────────────────────
        self._publish_can(voltages, current)

        # ── Record history ────────────────────────────────────────────────
        self._record(voltages, current)

    # ── Fault detection ───────────────────────────────────────────────────

    def _detect_faults(self, voltages: List[float], current: float) -> List[FaultCode]:
        faults = []
        for v in voltages:
            if v > OV_THRESH:
                faults.append(FaultCode.OVERVOLTAGE)
            if v < UV_THRESH:
                faults.append(FaultCode.UNDERVOLTAGE)
        if abs(current) > OC_THRESH:
            faults.append(FaultCode.OVERCURRENT)
        for c in self.cells:
            if c.temperature > OT_THRESH:
                faults.append(FaultCode.OVERTEMPERATURE)
        return list(set(faults))

    # ── Cell balancing ────────────────────────────────────────────────────

    def _run_balancing(self, voltages: List[float]):
        """Passive top balancing — bleed highest cells toward lowest."""
        v_min = min(voltages)
        for i, (cell, v) in enumerate(zip(self.cells, voltages)):
            cell.balancing = (v - v_min) > BALANCE_THRESH

    # ── CAN publish ───────────────────────────────────────────────────────

    def _publish_can(self, voltages: List[float], current: float):
        pack_v = sum(voltages)

        self.can.send(CANMessage(
            msg_id=0x100, name="BMS_STATUS", timestamp=self.time,
            data={
                "pack_voltage": round(pack_v, 3),
                "pack_soc_pct": round(self._pack_soc * 100, 1),
                "current_A":    round(current, 2),
                "state":        self.state.value,
                "fault_count":  len(self.faults),
            }
        ))
        self.can.send(CANMessage(
            msg_id=0x101, name="BMS_CELLS", timestamp=self.time,
            data={f"cell{i+1}_V": round(v, 4) for i, v in enumerate(voltages)}
        ))
        self.can.send(CANMessage(
            msg_id=0x102, name="BMS_THERMAL", timestamp=self.time,
            data={f"cell{i+1}_T": round(c.temperature, 1)
                  for i, c in enumerate(self.cells)}
        ))

    # ── History recording ─────────────────────────────────────────────────

    def _record(self, voltages: List[float], current: float):
        h = self.history
        h["time"].append(self.time)
        h["pack_voltage"].append(sum(voltages))
        h["pack_soc"].append(self._pack_soc * 100)
        h["current"].append(current)
        h["state"].append(self.state.value)
        h["faults"].append([f.name for f in self.faults])
        for i, (cell, v) in enumerate(zip(self.cells, voltages)):
            h["cell_voltages"][i].append(v)
            h["cell_socs"][i].append(cell.soc * 100)
            h["cell_ekf_socs"][i].append(cell.ekf_soc * 100)
            h["cell_temps"][i].append(cell.temperature)
            h["balancing"][i].append(cell.balancing)

    # ── Properties ────────────────────────────────────────────────────────

    @property
    def pack_voltage(self) -> float:
        return sum(c.voltage for c in self.cells)

    @property
    def pack_soc(self) -> float:
        return self._pack_soc

    @property
    def isolation_resistance_mohm(self) -> float:
        return self._riso

    def summary(self) -> str:
        lines = [
            f"── BMS Status @ t={self.time:.0f}s ──────────────────",
            f"  State       : {self.state.value}",
            f"  Pack voltage: {self.pack_voltage:.3f} V",
            f"  Pack SoC    : {self._pack_soc*100:.1f}%",
            f"  Faults      : {[f.name for f in self.faults] or 'None'}",
            f"  Riso        : {self._riso:.2f} MΩ",
        ]
        for i, cell in enumerate(self.cells):
            lines.append(
                f"  Cell {i+1}      : {cell.voltage:.3f}V  "
                f"SoC={cell.soc*100:.1f}%  EKF={cell.ekf_soc*100:.1f}%  "
                f"T={cell.temperature:.1f}°C  "
                f"{'[BAL]' if cell.balancing else ''}"
            )
        return "\n".join(lines)
