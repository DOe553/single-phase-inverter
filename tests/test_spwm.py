"""
Unit tests for the SPWM modulator and InverterConfig validation.

Run with:  pytest tests/
"""

import numpy as np
import pytest

from src.config import InverterConfig
from src.modulator.spwm import compute_duty_cycles, duty_to_pulse_widths_us


# ---------------------------------------------------------------------------
# InverterConfig validation
# ---------------------------------------------------------------------------


class TestInverterConfigValidation:
    def _valid_cfg(self, **overrides) -> InverterConfig:
        cfg = InverterConfig(f_grid=50.0, f_sw=10_000.0, m_index=0.8, dead_time_us=2)
        for k, v in overrides.items():
            setattr(cfg, k, v)
        return cfg

    def test_valid_defaults(self):
        InverterConfig().validate()  # must not raise

    def test_f_grid_too_low(self):
        with pytest.raises(ValueError, match="f_grid"):
            self._valid_cfg(f_grid=0.5).validate()

    def test_f_grid_too_high(self):
        with pytest.raises(ValueError, match="f_grid"):
            self._valid_cfg(f_grid=500.0).validate()

    def test_f_sw_too_low(self):
        with pytest.raises(ValueError, match="f_sw"):
            self._valid_cfg(f_sw=500.0).validate()

    def test_m_index_zero(self):
        with pytest.raises(ValueError, match="m_index"):
            self._valid_cfg(m_index=0.0).validate()

    def test_m_index_above_one(self):
        with pytest.raises(ValueError, match="m_index"):
            self._valid_cfg(m_index=1.01).validate()

    def test_dead_time_too_large(self):
        # T_sw = 100 µs; dead_time = 60 µs → 2·60 > 100
        with pytest.raises(ValueError, match="dead_time"):
            self._valid_cfg(f_sw=10_000.0, dead_time_us=60).validate()

    def test_frequency_ratio_too_low(self):
        # f_grid=200 Hz and f_sw=1000 Hz are individually valid,
        # but ratio = 1000/200 = 5 < 9 → must raise
        with pytest.raises(ValueError, match="ratio"):
            self._valid_cfg(f_grid=200.0, f_sw=1_000.0).validate()

    def test_n_sw_per_period(self):
        cfg = InverterConfig(f_grid=50.0, f_sw=10_000.0)
        assert cfg.n_sw_per_period == 200

    def test_T_sw_us(self):
        cfg = InverterConfig(f_sw=10_000.0)
        assert cfg.T_sw_us == pytest.approx(100.0)


# ---------------------------------------------------------------------------
# compute_duty_cycles
# ---------------------------------------------------------------------------


class TestComputeDutyCycles:
    def test_length_equals_n(self):
        d = compute_duty_cycles(f_grid=50.0, f_sw=10_000.0, m_index=0.8)
        assert len(d) == 200   # N = 10000/50

    def test_range_within_unit_interval(self):
        for m in [0.1, 0.5, 0.9, 1.0]:
            d = compute_duty_cycles(50.0, 10_000.0, m)
            assert np.all(d >= 0.0), f"m={m}: duty below 0"
            assert np.all(d <= 1.0), f"m={m}: duty above 1"

    def test_midpoint_at_half_period(self):
        """d at θ=0 and θ=π should be 0.5 (sine crosses zero)."""
        d = compute_duty_cycles(50.0, 10_000.0, 0.8)
        N = len(d)
        assert d[0] == pytest.approx(0.5, abs=1e-6)
        assert d[N // 2] == pytest.approx(0.5, abs=1e-3)

    def test_peak_near_quarter_period(self):
        """Maximum duty cycle should be ≈ 0.5·(1+m) near θ=π/2."""
        m = 0.8
        d = compute_duty_cycles(50.0, 10_000.0, m)
        assert d.max() == pytest.approx(0.5 * (1.0 + m), abs=0.01)

    def test_trough_near_three_quarter_period(self):
        """Minimum duty cycle should be ≈ 0.5·(1-m) near θ=3π/2."""
        m = 0.8
        d = compute_duty_cycles(50.0, 10_000.0, m)
        assert d.min() == pytest.approx(0.5 * (1.0 - m), abs=0.01)

    def test_mean_is_half(self):
        """Average duty cycle must equal 0.5 (half-wave symmetry)."""
        d = compute_duty_cycles(50.0, 10_000.0, 0.8)
        assert d.mean() == pytest.approx(0.5, abs=0.01)

    def test_different_grid_frequencies(self):
        for f_grid in [50.0, 60.0]:
            d = compute_duty_cycles(f_grid, 10_000.0, 0.8)
            assert len(d) == round(10_000.0 / f_grid)

    def test_full_modulation_clips_to_unit_interval(self):
        """m=1.0 should not produce values outside [0, 1] due to clipping."""
        d = compute_duty_cycles(50.0, 10_000.0, 1.0)
        assert np.all(d >= 0.0)
        assert np.all(d <= 1.0)


# ---------------------------------------------------------------------------
# duty_to_pulse_widths_us
# ---------------------------------------------------------------------------


class TestDutyToPulseWidths:
    _T_SW = 100.0   # µs  (10 kHz switching)
    _DT = 2         # µs  dead time

    def _compute(self, m=0.8):
        d = compute_duty_cycles(50.0, 10_000.0, m)
        return duty_to_pulse_widths_us(d, self._T_SW, self._DT)

    def test_minimum_pulse_width_is_one(self):
        t_pos, t_neg = self._compute(m=1.0)   # extremes most likely to hit 0
        assert np.all(t_pos >= 1), "t_pos contains values < 1 µs"
        assert np.all(t_neg >= 1), "t_neg contains values < 1 µs"

    def test_period_conservation(self):
        """t_pos + dead + t_neg + dead ≈ T_sw for each cycle."""
        t_pos, t_neg = self._compute()
        total = t_pos + t_neg + 2 * self._DT
        # Allow ±1 µs rounding per cycle
        assert np.all(np.abs(total - round(self._T_SW)) <= 2), (
            f"Period not conserved: min={total.min()}, max={total.max()}"
        )

    def test_positive_phase_longer_in_first_quarter(self):
        """In the first quarter of the sine (θ ∈ [0°, 90°)), d > 0.5,
        so Q1/Q4 should be ON longer than Q2/Q3."""
        t_pos, t_neg = self._compute(m=0.8)
        N = len(t_pos)
        q1 = slice(1, N // 4)    # skip k=0 where sin=0 → d≈0.5
        assert np.all(t_pos[q1] >= t_neg[q1])
