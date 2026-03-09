"""
H-Bridge inverter controller using pigpio DMA-backed waveforms.

Hardware requirements
---------------------
* Raspberry Pi (any model with 40-pin header).
* pigpio daemon must be running:  ``sudo pigpiod``
* Gate drivers connected to the four GPIOs defined in InverterConfig.

Waveform strategy
-----------------
One full grid period is pre-computed as a pigpio waveform (~N·4 pulses for
N switching cycles).  The waveform is sent in REPEAT mode.  A background
thread rebuilds and hot-swaps the waveform every grid period using
``wave_send_using_mode(WAVE_MODE_REPEAT_SYNC)`` so that parameter changes
(e.g. modulation-index ramps) are applied without glitches or gaps.

Safety
------
* All gate outputs are driven LOW on stop() — this is the safe open-circuit
  state for most gate-driver ICs (active-HIGH enable).
* Dead time is enforced in every switching cycle (never bypassed here).
* Do NOT set BYPASS_PROTECTION = True without hardware over-current / OV
  protection at the gate-driver or MCU level.
"""

import threading
import time

import pigpio

from src.config import InverterConfig
from src.modulator.spwm import compute_duty_cycles, duty_to_pulse_widths_us


class HBridgeController:
    """
    Drives a single-phase H-bridge via SPWM using pigpio waveforms.

    Usage::

        cfg = InverterConfig(f_grid=50, f_sw=10_000, m_index=0.8)
        ctrl = HBridgeController(cfg)
        ctrl.start()
        # … application code …
        ctrl.stop()
    """

    # Maximum number of simultaneously buffered waveforms.  pigpio supports
    # up to 250 wave IDs; keeping only 2 is more than enough.
    _WAVE_POOL_SIZE = 2

    def __init__(self, config: InverterConfig) -> None:
        self.config = config
        self._pi: pigpio.pi | None = None
        self._wave_id: int = -1
        self._running: bool = False
        self._lock = threading.Lock()
        self._refresh_thread: threading.Thread | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start(self) -> None:
        """
        Connect to pigpio daemon, configure GPIO outputs, and start SPWM.

        Raises
        ------
        RuntimeError
            If the pigpio daemon is not reachable (``sudo pigpiod`` not run).
        """
        self._pi = pigpio.pi()
        if not self._pi.connected:
            raise RuntimeError(
                "Cannot connect to pigpio daemon.  Start it with:  sudo pigpiod"
            )

        for pin in self._output_pins:
            self._pi.set_mode(pin, pigpio.OUTPUT)
            self._pi.write(pin, 0)   # gates LOW before PWM starts

        self._running = True
        self._wave_id = self._build_and_send_first_waveform()

        self._refresh_thread = threading.Thread(
            target=self._refresh_loop,
            name="waveform-refresh",
            daemon=True,
        )
        self._refresh_thread.start()

    def stop(self) -> None:
        """Stop PWM, drive all gates LOW, and release pigpio resources."""
        self._running = False

        if self._pi and self._pi.connected:
            self._pi.wave_tx_stop()
            for pin in self._output_pins:
                self._pi.write(pin, 0)   # safe state: all gates OFF
            with self._lock:
                if self._wave_id >= 0:
                    try:
                        self._pi.wave_delete(self._wave_id)
                    except Exception:
                        pass
                    self._wave_id = -1
            self._pi.stop()

        self._pi = None

    def set_modulation_index(self, m_index: float) -> None:
        """
        Update the modulation index during operation.

        The change is applied at the next waveform refresh boundary
        (≤ 1 grid period latency).

        Parameters
        ----------
        m_index : New modulation index in (0, 1].
        """
        if not (0.0 < m_index <= 1.0):
            raise ValueError(f"m_index must be in (0, 1], got {m_index}")
        self.config.m_index = m_index

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @property
    def _output_pins(self) -> list[int]:
        c = self.config
        return [c.pin_q1, c.pin_q2, c.pin_q3, c.pin_q4]

    def _build_waveform(self) -> int:
        """
        Pre-compute SPWM duty cycles and construct a pigpio waveform for one
        complete grid period.

        Returns
        -------
        wave_id : int
            pigpio waveform identifier.
        """
        cfg = self.config
        duty_cycles = compute_duty_cycles(cfg.f_grid, cfg.f_sw, cfg.m_index)
        t_pos_arr, t_neg_arr = duty_to_pulse_widths_us(
            duty_cycles, cfg.T_sw_us, cfg.dead_time_us
        )
        dt = cfg.dead_time_us

        # GPIO bitmasks for pigpio pulse objects
        Q1 = 1 << cfg.pin_q1
        Q2 = 1 << cfg.pin_q2
        Q3 = 1 << cfg.pin_q3
        Q4 = 1 << cfg.pin_q4
        ALL = Q1 | Q2 | Q3 | Q4

        pulses: list[pigpio.pulse] = []
        for t_pos, t_neg in zip(t_pos_arr, t_neg_arr):
            # Positive phase: Q1 & Q4 ON, Q2 & Q3 OFF
            pulses.append(pigpio.pulse(Q1 | Q4, Q2 | Q3, int(t_pos)))
            # Dead time: all gates OFF
            pulses.append(pigpio.pulse(0, ALL, dt))
            # Negative phase: Q2 & Q3 ON, Q1 & Q4 OFF
            pulses.append(pigpio.pulse(Q2 | Q3, Q1 | Q4, int(t_neg)))
            # Dead time: all gates OFF
            pulses.append(pigpio.pulse(0, ALL, dt))

        self._pi.wave_add_generic(pulses)
        return self._pi.wave_create()

    def _build_and_send_first_waveform(self) -> int:
        """Build the initial waveform and start repeating it."""
        wave_id = self._build_waveform()
        self._pi.wave_send_repeat(wave_id)
        return wave_id

    def _refresh_loop(self) -> None:
        """
        Background thread: rebuilds the waveform every grid period and
        hot-swaps it using WAVE_MODE_REPEAT_SYNC for glitch-free updates.
        """
        T_grid_s = 1.0 / self.config.f_grid

        while self._running:
            time.sleep(T_grid_s)
            if not self._running:
                break

            try:
                new_id = self._build_waveform()
                # Switch at the next waveform boundary (no gap, no glitch)
                self._pi.wave_send_using_mode(
                    new_id, pigpio.WAVE_MODE_REPEAT_SYNC
                )
                # Wait one period so the old wave is no longer transmitting
                time.sleep(T_grid_s)

                with self._lock:
                    old_id = self._wave_id
                    self._wave_id = new_id

                if old_id >= 0:
                    try:
                        self._pi.wave_delete(old_id)
                    except Exception:
                        pass  # wave may already be gone

            except Exception as exc:
                print(f"[HBridgeController] Waveform refresh error: {exc}")
                self._running = False
                break
