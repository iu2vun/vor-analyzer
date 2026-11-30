"""vor_gen.py — generatore VOR per test in loopback (IQ complesso per il Tx)."""
from __future__ import annotations
import numpy as np

F_REF, F_SUB, F_DEV = 30.0, 9960.0, 480.0

_MORSE = {"A": ".-", "B": "-...", "C": "-.-.", "D": "-..", "E": ".", "F": "..-.",
          "G": "--.", "H": "....", "I": "..", "J": ".---", "K": "-.-", "L": ".-..",
          "M": "--", "N": "-.", "O": "---", "P": ".--.", "Q": "--.-", "R": ".-.",
          "S": "...", "T": "-", "U": "..-", "V": "...-", "W": ".--", "X": "-..-",
          "Y": "-.--", "Z": "--..", "0": "-----", "1": ".----", "2": "..---",
          "3": "...--", "4": "....-", "5": ".....", "6": "-....", "7": "--...",
          "8": "---..", "9": "----."}


def _ident_keying(text, fs, n, dit=0.1):
    """Keying di UN ident seguito da silenzio fino a riempire n campioni.
    Niente tiling: cosi' su buffer ciclico si ottiene un ident per loop separato
    da un lungo gap (come un navaid reale), e il decoder non vede tagli."""
    if not text:
        return np.zeros(n)
    seq = []
    for ch in text.upper():
        for sym in _MORSE.get(ch, ""):
            seq.append((1, 1 if sym == "." else 3)); seq.append((0, 1))
        seq.append((0, 2))
    pat = []
    for st, u in seq:
        pat += [st] * int(round(u * dit * fs))
    pat = np.array(pat or [0], float)
    out = np.zeros(n)
    out[:min(n, len(pat))] = pat[:n]
    return out


def ident_buffer_dur(text, dit=0.1, min_dur=1.0, max_dur=8.0):
    """Durata (s, intero) del buffer per contenere l'ident + gap, coerente coi toni."""
    if not text:
        return min_dur
    units = _ident_units(text)
    need = units * dit + 0.6           # ident + margine di gap finale
    return float(min(max_dur, max(min_dur, np.ceil(need))))


def _ident_units(text):
    """Unita' di tempo (dit) totali della stringa Morse, gap inclusi."""
    u = 0
    for ch in text.upper():
        for sym in _MORSE.get(ch, ""):
            u += (1 if sym == "." else 3) + 1     # mark + gap intra-lettera
        u += 2                                     # gap di lettera (tot 3)
    return u + 4                                    # gap di parola


def _fit_dit(text, dur, dit_max=0.12):
    """Sceglie il dit piu' grande (fino a dit_max) per cui l'ident entra in dur."""
    u = _ident_units(text)
    return min(dit_max, max(0.02, dur * 0.92 / u)) if u else dit_max


def gen_vor(radial_deg, fs, dur, mode="cvor",
            var_depth=0.30, sub_depth=0.30, ident="", ident_depth=0.10,
            ident_freq=1020.0, f_offset=0.0,
            var_on=True, sub_on=True, fm_on=True, ident_on=True):
    """IQ complesso di un VOR alla radiale data (f_offset = collocazione in IF).

    'tone delete' — flag per accendere/spegnere i singoli componenti:
      var_on   : 30 Hz variabile (AM)
      sub_on   : sottoportante 9960
      fm_on    : modulazione FM 30 Hz sulla sottoportante (se off -> tono puro 9960)
      ident_on : tono Voice/Ident
    """
    n = int(fs * dur)
    t = np.arange(n) / fs
    theta = np.radians(radial_deg)
    beta = F_DEV / F_REF

    # --- 30 Hz variabile (AM diretta) ---
    var = var_depth * np.cos(2 * np.pi * F_REF * t + theta) if var_on else 0.0

    # --- sottoportante 9960 (con o senza FM) ---
    if sub_on:
        phi = beta * np.sin(2 * np.pi * F_REF * t) if fm_on else 0.0
        sub = sub_depth * np.cos(2 * np.pi * F_SUB * t + phi)
    else:
        sub = 0.0

    if mode == "dvor":   # ruoli AM/FM scambiati
        var = sub_depth * np.cos(2 * np.pi * F_REF * t) if var_on else 0.0
        if sub_on:
            phi = beta * np.sin(2 * np.pi * F_REF * t + theta) if fm_on else 0.0
            sub = var_depth * np.cos(2 * np.pi * F_SUB * t + phi)
        else:
            sub = 0.0

    m = var + sub
    if ident and ident_on:
        dit = _fit_dit(ident, dur, 0.1)
        m = m + ident_depth * _ident_keying(ident, fs, n, dit=dit) * np.cos(2 * np.pi * ident_freq * t)

    iq = (1.0 + m).astype(np.complex128)
    if f_offset:
        iq = iq * np.exp(1j * 2 * np.pi * f_offset * t)
    return iq / np.max(np.abs(iq))
