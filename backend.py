"""
backend.py — backend SDR per l'analizzatore VOR.

PyadiBackend: LibreSDR/Pluto via pyadi-iio (USB o IP), offset tuning, cattura
di 1 secondo contiguo (rx_buffer = 1 s) per la misura coerente in stile R&S.
SimBackend: VOR sintetico in IF, per sviluppo/test senza hardware.
"""
from __future__ import annotations
import numpy as np


def scan_devices():
    """Contesti IIO disponibili: [(uri, descrizione)]. Sicuro senza hardware."""
    try:
        import iio
        return list(iio.scan_contexts().items())
    except Exception as e:
        return [("__error__", f"scan non disponibile: {e}")]


class PyadiBackend:
    def __init__(self, uri="usb:", device="ad9361", channel=0,
                 sample_rate=1_000_000, chunk_time=0.25):
        self.uri = uri
        self.device = device
        self.channel = int(channel)
        self.sample_rate = float(sample_rate)
        self.chunk_time = float(chunk_time)
        self.if_offset = 0.0
        self.sdr = None
        self._tx_active = False
        self.overload = False
        self.peak_dbfs = -99.0

    def open(self):
        import adi
        cls = {"ad9361": adi.ad9361, "pluto": adi.Pluto}[self.device]
        self.sdr = cls(uri=self.uri)

    def close(self):
        try:
            self.stop_tx()
        finally:
            self.sdr = None

    def configure_rx(self, freq_hz, gain, if_offset=50_000.0, bandwidth=200_000):
        s = self.sdr
        ch = self.channel
        self.if_offset = float(if_offset)
        try:
            s.rx_enabled_channels = [ch]
        except Exception:
            pass
        s.sample_rate = int(self.sample_rate)
        s.rx_rf_bandwidth = int(bandwidth)
        s.rx_lo = int(freq_hz - if_offset)        # offset tuning
        s.rx_buffer_size = int(self.sample_rate * self.chunk_time)  # chunk (sliding)
        if gain == "auto":
            setattr(s, f"gain_control_mode_chan{ch}", "slow_attack")
        else:
            setattr(s, f"gain_control_mode_chan{ch}", "manual")
            setattr(s, f"rx_hardwaregain_chan{ch}", float(gain))

    def read(self):
        x = self.sdr.rx()
        if isinstance(x, list):
            x = x[self.channel] if self.channel < len(x) else x[0]
        raw = np.asarray(x)
        # rilevamento clipping ADC: campioni vicini al fondo scala 12-bit (~2048)
        pk = max(float(np.max(np.abs(raw.real))), float(np.max(np.abs(raw.imag))))
        self.overload = pk >= 2040.0
        self.peak_dbfs = 20.0 * np.log10(pk / 2048.0 + 1e-12)
        return raw.astype(np.complex128) / 2048.0

    # --- generazione per loopback ---
    def configure_tx(self, freq_hz, gain, bandwidth=300_000):
        s = self.sdr
        ch = self.channel
        try:
            s.tx_enabled_channels = [ch]
        except Exception:
            pass
        s.sample_rate = int(self.sample_rate)
        s.tx_rf_bandwidth = int(bandwidth)
        s.tx_lo = int(freq_hz)
        setattr(s, f"tx_hardwaregain_chan{ch}", float(gain))

    def transmit_cyclic(self, iq):
        s = self.sdr
        if self._tx_active:
            s.tx_destroy_buffer()
        s.tx_cyclic_buffer = True
        s.tx((iq / (np.max(np.abs(iq)) + 1e-12) * (2 ** 14)).astype(np.complex64))
        self._tx_active = True

    def stop_tx(self):
        if self.sdr is not None and self._tx_active:
            self.sdr.tx_destroy_buffer()
            self._tx_active = False


class SimBackend:
    """VOR sintetico a +if_offset con spur DC e rumore, per test senza hardware.
    Genera un buffer coerente di 1 s e lo eroga a fette (wrap continuo) cosi'
    la finestra scorrevole resta a fase continua."""
    def __init__(self, radial=123.4, ident="OK", snr_db=30.0,
                 sample_rate=1_000_000, chunk_time=0.25):
        self.radial = radial
        self.ident = ident
        self.snr_db = snr_db
        self.sample_rate = float(sample_rate)
        self.chunk_time = float(chunk_time)
        self.if_offset = 50_000.0
        self._buf = None
        self._idx = 0
        self.overload = False
        self.peak_dbfs = -10.0

    def open(self): pass
    def close(self): pass

    def configure_rx(self, freq_hz, gain, if_offset=50_000.0, bandwidth=200_000):
        from vor_gen import gen_vor, ident_buffer_dur
        self.if_offset = float(if_offset)
        dur = ident_buffer_dur(self.ident)
        self._buf = gen_vor(self.radial, self.sample_rate, dur,
                            ident=self.ident, f_offset=self.if_offset)
        self._idx = 0

    def read(self):
        n = int(self.sample_rate * self.chunk_time)
        if self._buf is None:
            self.configure_rx(0, 0, self.if_offset)
        idx = np.arange(self._idx, self._idx + n) % len(self._buf)
        self._idx = (self._idx + n) % len(self._buf)
        sig = self._buf[idx]
        p = np.mean(np.abs(self._buf) ** 2)
        nstd = np.sqrt(p / (2 * 10 ** (self.snr_db / 10)))
        noise = nstd * (np.random.randn(n) + 1j * np.random.randn(n))
        return sig + (0.6 + 0.4j) + noise

    def configure_tx(self, *a, **k): pass
    def transmit_cyclic(self, iq): print(f"[SIM] Tx {len(iq)} campioni (no-op)")
    def stop_tx(self): pass

# ============================================================================
# Backend UHD (Ettus Research USRP) — stessa interfaccia di PyadiBackend.
# Richiede UHD + bindings Python (es. `apt install uhd-host python3-uhd`).
# RX: streaming continuo fc32. TX: buffer ciclico emulato con un thread che
# ritrasmette in loop il buffer (UHD non ha il cyclic buffer di libiio).
# ============================================================================
import threading


def uhd_find(args=""):
    """Elenco delle USRP rilevate (stringhe di device-args)."""
    try:
        import uhd
        devs = uhd.find(args)
        return [str(d) for d in devs] or ["(nessuna USRP trovata)"]
    except Exception as e:
        return [f"__error__: {e}"]


class UhdBackend:
    def __init__(self, args="", channel=0,
                 sample_rate=1_000_000, chunk_time=0.25):
        self.args = args
        self.channel = int(channel)
        self.sample_rate = float(sample_rate)
        self.chunk_time = float(chunk_time)
        self.if_offset = 0.0
        self.usrp = None
        self.rx_streamer = None
        self.tx_streamer = None
        self._rx_buf = None
        self._rx_md = None
        self._tx_thread = None
        self._tx_stop = None
        self.overload = False
        self.peak_dbfs = -99.0

    def open(self):
        import uhd
        self.usrp = uhd.usrp.MultiUSRP(self.args)

    def close(self):
        try:
            self.stop_tx()
        finally:
            self._stop_rx()
            self.usrp = None

    # ----------------------------------------------------------------- RX
    def configure_rx(self, freq_hz, gain, if_offset=50_000.0, bandwidth=200_000):
        import uhd
        u = self.usrp
        ch = self.channel
        self.if_offset = float(if_offset)
        u.set_rx_rate(self.sample_rate, ch)
        self.sample_rate = float(u.get_rx_rate(ch))      # rate effettivo
        # offset tuning: LO sotto la portante, il front_end fa la conversione fine
        u.set_rx_freq(uhd.types.TuneRequest(freq_hz - if_offset), ch)
        try:
            u.set_rx_bandwidth(float(bandwidth), ch)
        except Exception:
            pass
        rng = u.get_rx_gain_range(ch)
        if gain == "auto":
            try:
                u.set_rx_agc(True, ch)
            except Exception:
                u.set_rx_gain(0.6 * (rng.start() + rng.stop()), ch)
        else:
            try:
                u.set_rx_agc(False, ch)
            except Exception:
                pass
            u.set_rx_gain(min(max(float(gain), rng.start()), rng.stop()), ch)

        st = uhd.usrp.StreamArgs("fc32", "sc16")
        st.channels = [ch]
        self.rx_streamer = u.get_rx_stream(st)
        self._rx_md = uhd.types.RXMetadata()
        self._rx_buf = np.zeros(self.rx_streamer.get_max_num_samps(), dtype=np.complex64)
        cmd = uhd.types.StreamCMD(uhd.types.StreamMode.start_cont)
        cmd.stream_now = True
        self.rx_streamer.issue_stream_cmd(cmd)

    def _stop_rx(self):
        if self.rx_streamer is not None:
            try:
                import uhd
                self.rx_streamer.issue_stream_cmd(
                    uhd.types.StreamCMD(uhd.types.StreamMode.stop_cont))
            except Exception:
                pass
            self.rx_streamer = None

    def read(self):
        import uhd
        n = int(self.sample_rate * self.chunk_time)
        out = np.empty(n, dtype=np.complex64)
        got = 0
        overflow = False
        guard = 0
        while got < n and guard < 4 * n:
            nr = self.rx_streamer.recv(self._rx_buf, self._rx_md, 1.0)
            ec = self._rx_md.error_code
            if ec == uhd.types.RXMetadataErrorCode.overflow:
                overflow = True
                guard += 1
                continue
            if ec == uhd.types.RXMetadataErrorCode.timeout:
                break
            take = min(nr, n - got)
            out[got:got + take] = self._rx_buf[:take]
            got += take
            guard += 1
        out = out[:got] if got < n else out
        pk = float(np.max(np.abs(out))) if got else 0.0
        self.overload = overflow or pk >= 0.95
        self.peak_dbfs = 20.0 * np.log10(pk + 1e-12)   # fc32 gia' in [-1, 1]
        return out.astype(np.complex128)

    # ----------------------------------------------------------------- TX
    def configure_tx(self, freq_hz, gain, bandwidth=200_000):
        import uhd
        u = self.usrp
        ch = self.channel
        u.set_tx_rate(self.sample_rate, ch)
        u.set_tx_freq(uhd.types.TuneRequest(freq_hz), ch)
        try:
            u.set_tx_bandwidth(float(bandwidth), ch)
        except Exception:
            pass
        rng = u.get_tx_gain_range(ch)
        gmax = rng.stop()
        # l'app usa gain "stile attenuazione" (0 = max, negativo = piu' debole);
        # UHD usa gain positivo 0..gmax -> mappa gmax + gain
        u.set_tx_gain(min(max(gmax + float(gain), rng.start()), gmax), ch)
        st = uhd.usrp.StreamArgs("fc32", "sc16")
        st.channels = [ch]
        self.tx_streamer = u.get_tx_stream(st)

    def transmit_cyclic(self, iq):
        import uhd
        self.stop_tx()
        buf = (iq / (np.max(np.abs(iq)) + 1e-12) * 0.7).astype(np.complex64)
        self._tx_stop = threading.Event()

        def _loop():
            md = uhd.types.TXMetadata()
            md.has_time_spec = False
            md.start_of_burst = True
            md.end_of_burst = False
            first = True
            while not self._tx_stop.is_set():
                md.start_of_burst = first
                self.tx_streamer.send(buf, md)
                first = False
            end = uhd.types.TXMetadata()
            end.end_of_burst = True
            try:
                self.tx_streamer.send(np.zeros(1, dtype=np.complex64), end)
            except Exception:
                pass

        self._tx_thread = threading.Thread(target=_loop, daemon=True)
        self._tx_thread.start()

    def stop_tx(self):
        if self._tx_stop is not None:
            self._tx_stop.set()
        if self._tx_thread is not None:
            self._tx_thread.join(timeout=1.0)
            self._tx_thread = None
        self._tx_stop = None
