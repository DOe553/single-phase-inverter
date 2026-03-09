"""
Sinusoidal PWM (SPWM) duty-cycle computation — bipolar modulation.

Modulation principle
--------------------
The sinusoidal reference r(θ) = m · sin(θ) is compared with a triangular
carrier.  For each switching cycle k the averaged duty cycle is:

    d_k = 0.5 · (1 + m · sin(θ_k))          θ_k = 2π·k/N

where  N = round(f_sw / f_grid)  is the number of switching cycles per one
grid period.

    d_k = 1  → Q1 & Q4 conduct the full switching period  (v_out = +V_dc)
    d_k = 0  → Q2 & Q3 conduct the full switching period  (v_out = −V_dc)

Dead time is handled by the hardware controller, not here.

Units
-----
All frequencies in Hz.  Duty cycles are dimensionless in [0, 1].
"""

import numpy as np


def compute_duty_cycles(
    f_grid: float,
    f_sw: float,
    m_index: float,
) -> np.ndarray:
    """
    Compute per-switching-cycle SPWM duty cycles for one full grid period.

    Parameters
    ----------
    f_grid  : Output (grid) frequency [Hz].
    f_sw    : Switching (carrier) frequency [Hz].
    m_index : Modulation index in (0, 1].

    Returns
    -------
    d : np.ndarray, shape (N,)
        Duty cycles d_k ∈ [0, 1] for k = 0 … N-1.
    """
    N = int(round(f_sw / f_grid))
    k = np.arange(N, dtype=float)
    theta_k = 2.0 * np.pi * k / N
    d = 0.5 * (1.0 + m_index * np.sin(theta_k))
    return np.clip(d, 0.0, 1.0)


def duty_to_pulse_widths_us(
    duty_cycles: np.ndarray,
    T_sw_us: float,
    dead_time_us: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert duty cycles to ON-time durations for each half of the H-bridge.

    For switching cycle k:
      t_pos_k  : microseconds Q1 & Q4 are ON  (positive phase)
      t_neg_k  : microseconds Q2 & Q3 are ON  (negative phase)

    Constraint:  t_pos_k + dead_time_us + t_neg_k + dead_time_us = T_sw_us
    Minimum ON time is 1 µs (pigpio lower bound).

    Parameters
    ----------
    duty_cycles  : Array of duty cycles in [0, 1], shape (N,).
    T_sw_us      : Switching period [µs].
    dead_time_us : Dead-time duration [µs].

    Returns
    -------
    t_pos : np.ndarray [µs] — ON time for Q1 & Q4.
    t_neg : np.ndarray [µs] — ON time for Q2 & Q3.
    """
    T_sw_i = round(T_sw_us)                       # integer µs period
    t_active = T_sw_i - 2 * dead_time_us          # total active time per cycle

    t_pos = np.maximum(1, np.round(duty_cycles * T_sw_i).astype(int) - dead_time_us)
    t_neg = np.maximum(1, T_sw_i - np.round(duty_cycles * T_sw_i).astype(int) - dead_time_us)
    return t_pos, t_neg
