#!/usr/bin/env python3
"""
Single-Phase H-Bridge Inverter — Raspberry Pi PWM Controller
=============================================================

Generates SPWM gate signals for a full H-bridge (4 transistors) using the
pigpio library for DMA-backed, microsecond-accurate GPIO timing.

Hardware wiring (BCM GPIO numbers, adjustable via --pin-* flags):

  GPIO 17  →  Gate driver  Q1  (High-side, left  leg)
  GPIO 27  →  Gate driver  Q2  (Low-side,  left  leg)
  GPIO 22  →  Gate driver  Q3  (High-side, right leg)
  GPIO 23  →  Gate driver  Q4  (Low-side,  right leg)

Prerequisites (on the Raspberry Pi):
  sudo pigpiod              # start the pigpio daemon (once per boot)
  pip install pigpio numpy  # Python dependencies

Quick start:
  python main.py                         # 50 Hz / 10 kHz / m=0.8
  python main.py --f-grid 60 --f-sw 20000 --modulation-index 0.9
  python main.py --sim --plot            # simulation: print + plot, no GPIO
"""

import argparse
import signal
import sys
import time


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Single-phase H-bridge inverter SPWM controller.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ---- Electrical parameters ----------------------------------------
    p.add_argument("--f-grid", type=float, default=50.0,
                   metavar="Hz",
                   help="Output (grid) frequency")
    p.add_argument("--f-sw", type=float, default=10_000.0,
                   metavar="Hz",
                   help="Switching (carrier) frequency")
    p.add_argument("--modulation-index", type=float, default=0.8,
                   metavar="0..1",
                   help="SPWM modulation index  (0 < m ≤ 1)")
    p.add_argument("--dead-time", type=int, default=2,
                   metavar="µs",
                   help="Inter-lock dead time between complementary gates")

    # ---- GPIO pin assignment (BCM) ------------------------------------
    p.add_argument("--pin-q1", type=int, default=17,
                   help="BCM GPIO for Q1 (High-side left)")
    p.add_argument("--pin-q2", type=int, default=27,
                   help="BCM GPIO for Q2 (Low-side left)")
    p.add_argument("--pin-q3", type=int, default=22,
                   help="BCM GPIO for Q3 (High-side right)")
    p.add_argument("--pin-q4", type=int, default=23,
                   help="BCM GPIO for Q4 (Low-side right)")

    # ---- Simulation / debug ------------------------------------------
    p.add_argument("--sim", action="store_true",
                   help="Simulation mode: print duty cycles, no GPIO access")
    p.add_argument("--plot", action="store_true",
                   help="(--sim only) Plot duty cycles with matplotlib")

    return p.parse_args()


def run_hardware(cfg) -> None:
    """Start the inverter on real hardware and block until interrupted."""
    from src.inverter.h_bridge_controller import HBridgeController

    controller = HBridgeController(cfg)

    def _shutdown(sig, frame):
        print("\nShutting down inverter — all gates driven LOW.")
        controller.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    controller.start()
    print(
        f"Inverter running:\n"
        f"  f_grid  = {cfg.f_grid} Hz\n"
        f"  f_sw    = {cfg.f_sw / 1_000:.1f} kHz  "
        f"(N = {cfg.n_sw_per_period} switching cycles/period)\n"
        f"  m       = {cfg.m_index}\n"
        f"  T_sw    = {cfg.T_sw_us:.1f} µs\n"
        f"  t_dead  = {cfg.dead_time_us} µs\n"
        f"  Pins    Q1={cfg.pin_q1}  Q2={cfg.pin_q2}  "
        f"Q3={cfg.pin_q3}  Q4={cfg.pin_q4}\n"
        f"Press Ctrl+C to stop."
    )

    while True:
        time.sleep(1)


def run_simulation(cfg, plot: bool) -> None:
    """Print (and optionally plot) SPWM duty cycles without touching GPIO."""
    from src.modulator.spwm import compute_duty_cycles, duty_to_pulse_widths_us
    import numpy as np

    duty_cycles = compute_duty_cycles(cfg.f_grid, cfg.f_sw, cfg.m_index)
    t_pos, t_neg = duty_to_pulse_widths_us(
        duty_cycles, cfg.T_sw_us, cfg.dead_time_us
    )
    N = len(duty_cycles)
    theta = 360.0 * np.arange(N) / N   # electrical angle [deg]

    print(
        f"\nSPWM Simulation\n"
        f"  f_grid  = {cfg.f_grid} Hz\n"
        f"  f_sw    = {cfg.f_sw / 1_000:.1f} kHz\n"
        f"  m       = {cfg.m_index}\n"
        f"  N       = {N} switching cycles per grid period\n"
        f"  T_sw    = {cfg.T_sw_us:.1f} µs   t_dead = {cfg.dead_time_us} µs\n"
    )
    print(f"{'k':>5}  {'θ [°]':>7}  {'d_k':>6}  "
          f"{'t_pos [µs]':>10}  {'t_neg [µs]':>10}")
    print("-" * 48)
    for k in range(N):
        print(f"{k:>5}  {theta[k]:>7.1f}  {duty_cycles[k]:>6.4f}  "
              f"{t_pos[k]:>10}  {t_neg[k]:>10}")

    if plot:
        _plot_simulation(theta, duty_cycles, t_pos, t_neg, cfg)


def _plot_simulation(theta, duty_cycles, t_pos, t_neg, cfg) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed — skipping plot.  pip install matplotlib")
        return

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

    axes[0].plot(theta, duty_cycles, color="steelblue", linewidth=1.5,
                 label="duty cycle $d_k$")
    axes[0].axhline(0.5, color="gray", linestyle="--", linewidth=0.8)
    axes[0].set_ylabel("Duty cycle $d_k$")
    axes[0].set_ylim(-0.05, 1.05)
    axes[0].legend(loc="upper right")
    axes[0].set_title(
        f"SPWM  —  f_grid={cfg.f_grid} Hz  |  "
        f"f_sw={cfg.f_sw/1000:.1f} kHz  |  m={cfg.m_index}"
    )
    axes[0].grid(True, alpha=0.3)

    axes[1].step(theta, t_pos, where="post", color="tab:green",
                 label="$t_{pos}$ (Q1 & Q4)", linewidth=1.2)
    axes[1].step(theta, t_neg, where="post", color="tab:red",
                 label="$t_{neg}$ (Q2 & Q3)", linewidth=1.2)
    axes[1].set_xlabel("Electrical angle θ [°]")
    axes[1].set_ylabel("ON time [µs]")
    axes[1].legend(loc="upper right")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


def main() -> None:
    args = parse_args()

    from src.config import InverterConfig

    cfg = InverterConfig(
        f_grid=args.f_grid,
        f_sw=args.f_sw,
        m_index=args.modulation_index,
        dead_time_us=args.dead_time,
        pin_q1=args.pin_q1,
        pin_q2=args.pin_q2,
        pin_q3=args.pin_q3,
        pin_q4=args.pin_q4,
    )
    cfg.validate()

    if args.sim:
        run_simulation(cfg, plot=args.plot)
    else:
        run_hardware(cfg)


if __name__ == "__main__":
    main()
