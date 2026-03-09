"""
Inverter configuration dataclass.

All physical quantities use SI units (Hz, s, V, A) unless explicitly noted.
"""
from dataclasses import dataclass


@dataclass
class InverterConfig:
    """
    Parameters for the single-phase H-bridge inverter PWM controller.

    H-Bridge topology (BCM GPIO pin assignment):

                V_DC
                 |
             [Q1]---+---[Q3]
                    |       |
                  LOAD      |
                    |       |
             [Q2]---+---[Q4]
                 |
                GND

    Switching states:
      Positive half-cycle : Q1 ON, Q4 ON  |  Q2 OFF, Q3 OFF
      Negative half-cycle : Q2 ON, Q3 ON  |  Q1 OFF, Q4 OFF
      Dead time           : all switches OFF
    """

    # --- Electrical parameters ------------------------------------------------
    f_grid: float = 50.0       # Hz  — output (grid) frequency
    f_sw: float = 10_000.0     # Hz  — switching (carrier) frequency
    m_index: float = 0.8       # pu  — SPWM modulation index  [0 < m ≤ 1]
    dead_time_us: int = 2      # µs  — inter-lock dead time between complementary gates

    # --- GPIO pin assignment (BCM numbering) ----------------------------------
    pin_q1: int = 17           # High-side, left  leg
    pin_q2: int = 27           # Low-side,  left  leg
    pin_q3: int = 22           # High-side, right leg
    pin_q4: int = 23           # Low-side,  right leg

    # -------------------------------------------------------------------------

    def validate(self) -> None:
        """Raise ValueError for any out-of-range or inconsistent parameter."""
        if not (1.0 <= self.f_grid <= 400.0):
            raise ValueError(
                f"f_grid={self.f_grid} Hz out of range [1, 400]"
            )
        if not (1_000.0 <= self.f_sw <= 100_000.0):
            raise ValueError(
                f"f_sw={self.f_sw} Hz out of range [1 000, 100 000]"
            )
        if not (0.0 < self.m_index <= 1.0):
            raise ValueError(
                f"m_index={self.m_index} out of range (0, 1]"
            )
        if not (1 <= self.dead_time_us <= 100):
            raise ValueError(
                f"dead_time_us={self.dead_time_us} µs out of range [1, 100]"
            )
        ratio = self.f_sw / self.f_grid
        if ratio < 9:
            raise ValueError(
                f"Frequency ratio f_sw/f_grid={ratio:.1f} is too low (min 9). "
                "Increase f_sw or reduce f_grid."
            )
        T_sw_us = 1_000_000.0 / self.f_sw
        if 2 * self.dead_time_us >= T_sw_us:
            raise ValueError(
                f"dead_time_us={self.dead_time_us} µs is too large for "
                f"T_sw={T_sw_us:.1f} µs. Reduce dead time or raise f_sw."
            )

    @property
    def n_sw_per_period(self) -> int:
        """Number of switching cycles per one grid period (N = f_sw / f_grid)."""
        return int(round(self.f_sw / self.f_grid))

    @property
    def T_sw_us(self) -> float:
        """Switching period in microseconds."""
        return 1_000_000.0 / self.f_sw
