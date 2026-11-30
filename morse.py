"""
morse.py — decodifica ident Morse robusta per i navaid (tono ~1020 Hz keyato).

Strategia:
  * si estrae l'inviluppo del tono ident a risoluzione fine (hop ~10 ms);
  * si accumula su una finestra lunga (~12 s) perche' l'ident si ripete ogni ~10 s
    e una finestra da 1 s non basta a contenerlo;
  * si stima l'unita' (dit) in modo robusto dai run piu' brevi (mark + gap corti);
  * si decodifica gestendo i tre gap (dit / lettera / parola);
  * si restituisce la PAROLA PIU' FREQUENTE: l'ident vero si ripete piu' volte,
    i frammenti ai bordi della finestra compaiono una sola volta -> robustezza
    all'allineamento e al rumore.
"""
from __future__ import annotations
from collections import Counter
import numpy as np

_MORSE = {
    ".-": "A", "-...": "B", "-.-.": "C", "-..": "D", ".": "E", "..-.": "F",
    "--.": "G", "....": "H", "..": "I", ".---": "J", "-.-": "K", ".-..": "L",
    "--": "M", "-.": "N", "---": "O", ".--.": "P", "--.-": "Q", ".-.": "R",
    "...": "S", "-": "T", "..-": "U", "...-": "V", ".--": "W", "-..-": "X",
    "-.--": "Y", "--..": "Z",
    "-----": "0", ".----": "1", "..---": "2", "...--": "3", "....-": "4",
    ".....": "5", "-....": "6", "--...": "7", "---..": "8", "----.": "9",
}


def tone_phasor(x, f, fs):
    n = len(x)
    t = np.arange(n) / fs
    return np.dot(x, np.exp(-1j * 2 * np.pi * f * t)) * 2.0 / n


def ident_envelope(comp, fs, f_tone=1020.0, hop=0.01):
    """Ampiezza del tono ident in finestre non sovrapposte di durata 'hop'.
    Ritorna (amp, fs_env) con fs_env = 1/hop."""
    h = max(1, int(hop * fs))
    nseg = len(comp) // h
    if nseg == 0:
        return np.zeros(0), 1.0 / hop
    amp = np.array([abs(tone_phasor(comp[k*h:(k+1)*h], f_tone, fs)) for k in range(nseg)])
    return amp, fs / h


def _runs(mask):
    """Lista (stato, lunghezza) dei run consecutivi nel booleano mask."""
    if len(mask) == 0:
        return []
    out = []
    cur = mask[0]; cnt = 1
    for v in mask[1:]:
        if v == cur:
            cnt += 1
        else:
            out.append((bool(cur), cnt)); cur = v; cnt = 1
    out.append((bool(cur), cnt))
    return out


def decode_morse(amp, fs_env):
    """Decodifica una stringa Morse dall'inviluppo del tono (ampiezza vs tempo)."""
    if len(amp) < 4:
        return ""
    base = np.percentile(amp, 15)
    pk = np.percentile(amp, 98)
    if pk - base < 1e-9:
        return ""
    thr = base + 0.45 * (pk - base)
    mask = amp > thr

    # despeckle: elimina run piu' corti di min_run (glitch di rumore alla soglia)
    min_run = max(2, int(round(0.03 * fs_env)))
    runs = _runs(mask)
    cleaned = []
    for st, ln in runs:
        if ln < min_run and cleaned:
            cleaned[-1] = (cleaned[-1][0], cleaned[-1][1] + ln)   # assorbi nel precedente
        elif ln < min_run and not cleaned:
            continue
        else:
            if cleaned and cleaned[-1][0] == st:
                cleaned[-1] = (st, cleaned[-1][1] + ln)
            else:
                cleaned.append((st, ln))
    runs = cleaned if cleaned else runs

    durs = [l / fs_env for _, l in runs]
    if len(durs) < 2:
        return ""
    # unita' (dit): mediana dei run brevi, scala robusta dal 10mo percentile
    ref = np.percentile(durs, 10)
    short = [d for d in durs if d < 1.8 * ref]
    unit = float(np.median(short)) if short else float(ref)
    if unit <= 0:
        return ""

    text = ""; sym = ""
    for (state, ln), dur in zip(runs, durs):
        if state:                                  # mark
            sym += "." if dur < 2 * unit else "-"
        else:                                      # space
            if dur > 5 * unit:                     # gap di parola
                if sym:
                    text += _MORSE.get(sym, ""); sym = ""
                text += " "
            elif dur > 2 * unit:                   # gap di lettera
                if sym:
                    text += _MORSE.get(sym, ""); sym = ""
            # else: gap intra-lettera -> continua il simbolo
    if sym:
        text += _MORSE.get(sym, "")

    words = [w for w in text.split(" ") if w]
    if not words:
        return ""
    return Counter(words).most_common(1)[0][0]


class IdentAccumulator:
    """Accumula l'inviluppo del tono ident su una finestra lunga e decodifica."""
    def __init__(self, fs_env=100.0, keep_s=12.0):
        self.fs_env = fs_env
        self.keep = int(keep_s * fs_env)
        self.buf = np.zeros(0)

    def push(self, amp):
        if len(amp):
            self.buf = np.concatenate((self.buf, amp))[-self.keep:]

    def decode(self):
        return decode_morse(self.buf, self.fs_env)

    def reset(self):
        self.buf = np.zeros(0)
