"""worker.py — acquisizione a finestra scorrevole per misura VOR fluida.

Accumula chunk da ~0.25 s in un buffer circolare da 1 s e ricalcola la misura
ad ogni chunk: la finestra di analisi resta 1 s (RBW ~1 Hz, fondo basso) ma il
display si aggiorna ~4 volte al secondo invece di "saltare" ogni secondo.
"""
from __future__ import annotations
import numpy as np
from PySide6.QtCore import QThread, Signal

from vor_dsp import front_end, measure_vor
from morse import IdentAccumulator, ident_envelope

FS_OUT = 31_250.0      # fs dopo decimazione (1 MHz / 32)
WINDOW_T = 1.0         # finestra di analisi (s)
IDENT_FS = 100.0       # risoluzione inviluppo ident (Hz)


class VORWorker(QThread):
    measurement = Signal(object)
    error = Signal(str)

    def __init__(self, backend, mode="cvor", phase_offset=0.0, window_t=WINDOW_T):
        super().__init__()
        self.backend = backend
        self.mode = mode
        self.phase_offset = phase_offset
        self.window_t = window_t
        self._ident = IdentAccumulator(fs_env=IDENT_FS, keep_s=25.0)
        self._running = False

    def stop(self):
        self._running = False

    def run(self):
        self._running = True
        ring = np.zeros(0, dtype=np.complex128)
        while self._running:
            try:
                chunk = self.backend.read()
                fs_in = self.backend.sample_rate
                need = int(fs_in * self.window_t)
                ring = np.concatenate((ring, chunk))[-need:]
                if len(ring) < need:           # ancora riempiendo la prima finestra
                    continue
                f_if = float(getattr(self.backend, "if_offset", 0.0))
                iq = front_end(ring, fs_in, f_if, FS_OUT)
                m = measure_vor(iq, FS_OUT, self.mode, self.phase_offset)
                m.overload = bool(getattr(self.backend, "overload", False))
                m.peak_dbfs = float(getattr(self.backend, "peak_dbfs", -99.0))
                # ident Morse: inviluppo del tono sul tratto piu' recente, accumulato
                new_n = max(1, int(len(chunk) * FS_OUT / fs_in))
                comp_new = np.abs(iq[-new_n:]) - np.mean(np.abs(iq[-new_n:]))
                f_tone = m.ident_freq if 800 < m.ident_freq < 1300 else 1020.0
                amp, _ = ident_envelope(comp_new, FS_OUT, f_tone, hop=1.0 / IDENT_FS)
                self._ident.push(amp)
                m.ident_text = self._ident.decode()
                self.measurement.emit(m)
            except Exception as e:
                self.error.emit(str(e))
                self.msleep(300)
