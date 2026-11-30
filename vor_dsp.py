"""
vor_dsp.py — DSP dedicato al VOR, mirato alla qualita' di misura R&S Avionics.

Catena: IQ grezzo (offset tuning) -> rimozione spur DC -> downconversion ->
decimazione -> filtro di canale -> demod AM d'inviluppo -> misure coerenti.

Misure prodotte (come il Result Summary R&S):
  30 Hz AM      : profondita' % + frequenza
  9.96 kHz AM   : profondita' % della sottoportante + frequenza
  30 Hz FM      : deviazione Hz della sottoportante + frequenza recuperata
  Voice/Ident   : profondita' % + frequenza del tono dominante in banda fonia
  FROM Phase    : radiale (confronto di fase dei due 30 Hz)
  Carrier Offset: offset della portante dalla sintonia
  RF Level      : livello relativo (dBFS)
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.signal import butter, sosfiltfilt, hilbert
from scipy.signal.windows import blackmanharris

F_REF = 30.0
F_SUB = 9960.0


# ----------------------------------------------------------------- primitive
def _sos_lp(fc, fs, order=6):
    return butter(order, fc / (fs / 2), btype="low", output="sos")


def _sos_bp(f1, f2, fs, order=4):
    return butter(order, [f1 / (fs / 2), f2 / (fs / 2)], btype="band", output="sos")


def lowpass_complex(iq, fc, fs, order=6):
    sos = _sos_lp(fc, fs, order)
    return sosfiltfilt(sos, iq.real) + 1j * sosfiltfilt(sos, iq.imag)


def tone_phasor(x, f, fs):
    """A*exp(j*phi) del tono f (correlazione DFT a singolo bin)."""
    n = len(x)
    t = np.arange(n) / fs
    return np.dot(x, np.exp(-1j * 2 * np.pi * f * t)) * 2.0 / n


def fm_discriminator(x, fs, fc):
    ph = np.unwrap(np.angle(hilbert(x)))
    inst = np.diff(ph) * fs / (2 * np.pi)
    return np.concatenate([inst[:1], inst]) - fc


def _parab(mag, k):
    """Interpolazione parabolica del picco: ritorna l'offset frazionario di bin."""
    if k <= 0 or k >= len(mag) - 1:
        return 0.0
    a, b, c = mag[k - 1], mag[k], mag[k + 1]
    d = a - 2 * b + c
    return 0.5 * (a - c) / d if d != 0 else 0.0


def _peak_freq(mag, fs, n, f_lo, f_hi):
    """Frequenza del picco di |spettro| nella banda [f_lo,f_hi] con interp. parabolica."""
    k0 = int(np.floor(f_lo * n / fs))
    k1 = int(np.ceil(f_hi * n / fs))
    seg = mag[k0:k1 + 1]
    if len(seg) == 0:
        return 0.0
    kp = k0 + int(np.argmax(seg))
    return (kp + _parab(mag, kp)) * fs / n


# ----------------------------------------------------------------- front-end
def front_end(iq, fs_in, f_if, fs_out):
    """Pulisce e porta a banda base un record IQ contiguo (idealmente ~1 s).

    Rimozione spur DC (media: in offset tuning il segnale e' a +f_if, media nulla),
    downconversion dell'offset, decimazione con anti-alias PIATTO sull'intera banda
    VOR (fino a ~10.6 kHz): cosi' il cluster 9960 non viene attenuato. L'inviluppo
    di un AM con indice <100% e' esattamente lineare, quindi non servono filtri
    stretti contro armoniche inesistenti.
    """
    if f_if != 0.0:
        iq = iq - np.mean(iq)
        n = np.arange(len(iq))
        iq = iq * np.exp(-1j * 2 * np.pi * f_if * n / fs_in)
    dec = int(round(fs_in / fs_out))
    if dec >= 2:
        iq = lowpass_complex(iq, fs_out * 0.46, fs_in, order=10)[::dec]
    return iq


# ----------------------------------------------------------------- misura
@dataclass
class VORMeasurement:
    am30_depth: float; am30_freq: float
    am30_thd: float
    am9960_depth: float; am9960_freq: float
    fm30_dev: float; fm30_freq: float
    ident_depth: float; ident_freq: float
    from_phase: float
    carrier_offset: float
    rf_level_dbfs: float
    spec_freqs: np.ndarray
    spec_db: np.ndarray
    valid: bool


def measure_vor(iq, fs, mode="cvor", phase_offset_deg=0.0):
    """Misura completa su un record IQ gia' pulito a banda base (fs ~25 kHz)."""
    n = len(iq)
    env = np.abs(iq)
    dc = np.mean(env) + 1e-12          # livello portante
    comp = env - dc                    # modulante demodulata

    # --- spettro di display: Blackman-Harris (lobi -92 dB -> fondo piatto) ---
    w = blackmanharris(n)
    wg = np.sum(w)
    spec = np.abs(np.fft.rfft(comp * w)) / wg * 2.0
    freqs = np.fft.rfftfreq(n, 1.0 / fs)
    spec_db = 20 * np.log10(spec / dc + 1e-12)     # dB relativi alla portante

    # spettro rettangolare (per i picchi di frequenza e Parseval, no perdite)
    C = np.fft.rfft(comp)
    mag = np.abs(C)

    # --- 30 Hz variabile (AM) ---
    var_ph = tone_phasor(comp, F_REF, fs)
    am30_depth = np.abs(var_ph) / dc
    am30_freq = _peak_freq(mag, fs, n, 20, 40)
    # THD del 30 Hz: armoniche 60..180 Hz rispetto alla fondamentale
    h_pow = np.sqrt(sum(np.abs(tone_phasor(comp, k * F_REF, fs))**2 for k in range(2, 7)))
    am30_thd = h_pow / (np.abs(var_ph) + 1e-12)

    # --- 9960 sottoportante (AM): FM con beta~16 -> energia sparsa sulle bande
    #     Bessel. Profondita' AM = ampiezza dell'intero cluster, misurata in modo
    #     PIATTO con Parseval sui bin FFT (un Butterworth non sarebbe piatto). ---
    band = (freqs >= F_SUB - 1100) & (freqs <= F_SUB + 1100)
    ms = np.sum(2.0 * np.abs(C[band]) ** 2) / (n ** 2)   # valore quadratico medio
    am9960_depth = np.sqrt(2.0 * ms) / dc                # ampiezza = sqrt(2)*RMS

    # --- 30 Hz FM (deviazione) e frequenza precisa della sottoportante ---
    sub_band = sosfiltfilt(_sos_bp(F_SUB - 1100, F_SUB + 1100, fs, order=6), comp)
    msg = fm_discriminator(sub_band, fs, F_SUB)
    ref_ph = tone_phasor(msg, F_REF, fs)
    fm30_dev = np.abs(ref_ph)
    fm30_freq = am30_freq
    am9960_freq = F_SUB + float(np.mean(msg))

    # --- FROM phase (radiale) ---
    if mode == "dvor":
        d = np.angle(ref_ph) - np.angle(var_ph)
    else:
        d = np.angle(var_ph) - np.angle(ref_ph)
    from_phase = (np.degrees(d) + phase_offset_deg) % 360.0

    # --- Voice/Ident: tono dominante in banda fonia (300-3500 Hz) ---
    k_lo, k_hi = int(300 * n / fs), int(3500 * n / fs)
    seg = mag[k_lo:k_hi].copy()
    ident_freq = _peak_freq(mag, fs, n, 300, 3500)
    ident_depth = np.abs(tone_phasor(comp, ident_freq, fs)) / dc if ident_freq else 0.0

    # --- Carrier Offset: picco dello spettro complesso vicino a 0 ---
    cspec = np.fft.fftshift(np.abs(np.fft.fft(iq * blackmanharris(n))))
    cfreq = np.fft.fftshift(np.fft.fftfreq(n, 1.0 / fs))
    m = np.abs(cfreq) < 400
    idx = np.where(m)[0]
    kp = idx[np.argmax(cspec[m])]
    carrier_offset = cfreq[kp]

    # --- RF level relativo ---
    rf_level = 20 * np.log10(np.sqrt(np.mean(env**2)) + 1e-12)

    valid = am30_depth > 0.02 and am9960_depth > 0.02
    return VORMeasurement(
        am30_depth, am30_freq, am30_thd, am9960_depth, am9960_freq,
        fm30_dev, fm30_freq, ident_depth, ident_freq, from_phase,
        float(carrier_offset), float(rf_level), freqs, spec_db, bool(valid))
