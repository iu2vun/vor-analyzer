"""
gui.py — analizzatore VOR dedicato, stile R&S Avionics.
Signal Summary + Result Summary (VOR) + Modulation Spectrum, finestra
scorrevole (fluida), riferimento portante + marker, controlli di scala,
FROM/TO, generatore con protezione del livello TX.
"""
from __future__ import annotations
import numpy as np
import pyqtgraph as pg
from collections import deque
from PySide6.QtCore import Qt, QPointF, QRectF
from PySide6.QtGui import QPainter, QPen, QColor, QFont
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QGroupBox,
    QComboBox, QPushButton, QLabel, QDoubleSpinBox, QCheckBox, QSlider,
    QLineEdit, QTableWidget, QTableWidgetItem, QHeaderView, QPlainTextEdit,
)

from worker import VORWorker, FS_OUT
from backend import scan_devices, uhd_find
from masks import MaskManager, default_vor_masks, MaskDialog

SDR_FS = 1_000_000.0
IF_OFFSET = 50_000.0
SPEC_MAX = 12_500.0
TX_MAX_DEFAULT = -20.0          # tetto di sicurezza Tx (protezione RX Libre)
MIN_DEPTH = 0.005              # sotto questa profondita' la freq/fase 30Hz e' inaffidabile
MONO = "font-family:monospace;"


class Compass(QWidget):
    def __init__(self):
        super().__init__()
        self.deg = 0.0
        self.setFixedSize(150, 150)

    def set(self, d):
        self.deg = d % 360.0; self.update()

    def paintEvent(self, _):
        p = QPainter(self); p.setRenderHint(QPainter.Antialiasing)
        cx = cy = 75; r = 60
        p.setPen(QPen(QColor("#445"), 2)); p.setBrush(QColor("#0d1117"))
        p.drawEllipse(QPointF(cx, cy), r, r)
        p.translate(cx, cy)
        for a in range(0, 360, 30):
            p.save(); p.rotate(a); p.setPen(QPen(QColor("#789"), 2))
            p.drawLine(0, -r, 0, -r + 9)
            p.setPen(QColor("#9ab")); p.setFont(QFont("monospace", 7))
            p.drawText(QRectF(-12, -r + 10, 24, 12), Qt.AlignCenter,
                       {0: "N", 90: "E", 180: "S", 270: "W"}.get(a, ""))
            p.restore()
        p.rotate(self.deg); p.setPen(QPen(QColor("#2ecc71"), 4))
        p.drawLine(0, 0, 0, -r + 14)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Tornado Laboratori \u2014 VOR Analyzer")
        self.resize(1180, 720)
        self.backend = None
        self.worker = None
        self._avg = None
        self._hist = deque(maxlen=120)   # storico radiale per statistiche/trend
        self.masks = MaskManager(default_vor_masks())
        self._mask_lines = []
        pg.setConfigOptions(antialias=True, background="#0d1117", foreground="#9ab")

        c = QWidget(); self.setCentralWidget(c)
        root = QVBoxLayout(c)
        root.addWidget(self._conn_bar())
        body = QHBoxLayout()
        body.addWidget(self._left(), 0)
        body.addWidget(self._right(), 1)
        root.addLayout(body)
        self.status = QLabel("Pronto."); root.addWidget(self.status)

    # ----------------------------------------------------- barra connessione
    def _conn_bar(self):
        box = QGroupBox("Sorgente / Sintonia"); l = QHBoxLayout(box)
        self.backend_sel = QComboBox(); self.backend_sel.addItems(
            ["pyadi-iio (Pluto/Libre)", "UHD (Ettus USRP)", "Simulato"])
        self.uri = QComboBox(); self.uri.setEditable(True); self.uri.addItem("usb:")
        self.uri.setMinimumWidth(170)
        self.btn_scan = QPushButton("Scansiona USB"); self.btn_scan.clicked.connect(self.scan)
        self.chan = QComboBox(); self.chan.addItems(["Ch1", "Ch2"])
        self.btn_conn = QPushButton("Connetti"); self.btn_conn.clicked.connect(self.connect_sdr)
        self.btn_disc = QPushButton("Disconnetti"); self.btn_disc.setEnabled(False)
        self.btn_disc.clicked.connect(self.disconnect_sdr)
        self.rx_lo = QDoubleSpinBox(); self.rx_lo.setRange(108, 118)
        self.rx_lo.setDecimals(3); self.rx_lo.setValue(113.500); self.rx_lo.setSuffix(" MHz")
        self.agc = QCheckBox("AGC")
        self.gain = QDoubleSpinBox(); self.gain.setRange(0, 70); self.gain.setValue(45)
        self.gain.setSuffix(" dB")
        self.vor_type = QComboBox(); self.vor_type.addItems(["cvor", "dvor"])
        self.btn_start = QPushButton("Avvia"); self.btn_start.setEnabled(False)
        self.btn_start.clicked.connect(self.start)
        self.btn_stop = QPushButton("Stop"); self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self.stop)
        for wdg in (QLabel("Backend:"), self.backend_sel, QLabel("URI:"), self.uri,
                    self.btn_scan, self.chan, self.btn_conn, self.btn_disc,
                    QLabel("RX:"), self.rx_lo, self.agc, self.gain,
                    QLabel("Tipo:"), self.vor_type, self.btn_start, self.btn_stop):
            l.addWidget(wdg)
        l.addStretch(1)
        return box

    # ----------------------------------------------------- colonna sinistra
    def _left(self):
        w = QWidget(); w.setMaximumWidth(440); col = QVBoxLayout(w)

        sig = QGroupBox("Signal Summary"); g = QGridLayout(sig)
        self.rf_freq = QLabel("\u2014"); self.car_off = QLabel("\u2014")
        self.rf_lvl = QLabel("\u2014")
        for lbl in (self.rf_freq, self.car_off, self.rf_lvl):
            lbl.setStyleSheet(MONO)
        g.addWidget(QLabel("RF Frequency:"), 0, 0); g.addWidget(self.rf_freq, 0, 1)
        g.addWidget(QLabel("Carrier Offset:"), 1, 0); g.addWidget(self.car_off, 1, 1)
        g.addWidget(QLabel("RF Level:"), 2, 0); g.addWidget(self.rf_lvl, 2, 1)
        col.addWidget(sig)

        res = QGroupBox("Result Summary (VOR)"); rl = QVBoxLayout(res)
        self.table = QTableWidget(5, 2)
        self.table.setHorizontalHeaderLabels(["Mod Depth / Dev", "Frequency"])
        self.row_labels = ["30 Hz AM", "9.96 kHz AM", "30 Hz FM", "Voice/Ident", "FROM Phase"]
        self.table.setVerticalHeaderLabels(self.row_labels)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setMinimumHeight(190)
        for r in range(5):
            for cc in range(2):
                it = QTableWidgetItem("\u2014"); it.setFont(QFont("monospace", 10))
                self.table.setItem(r, cc, it)
        rl.addWidget(self.table)
        col.addWidget(res)

        ph = QGroupBox("Bearing"); pl = QHBoxLayout(ph)
        self.compass = Compass(); pl.addWidget(self.compass)
        right = QVBoxLayout()
        topbar = QHBoxLayout()
        self.fromto = QComboBox(); self.fromto.addItems(["FROM", "TO"])
        self.fromto.currentTextChanged.connect(self._update_bearing_label)
        topbar.addWidget(QLabel("Modo:")); topbar.addWidget(self.fromto); topbar.addStretch(1)
        right.addLayout(topbar)
        self.from_lbl = QLabel("\u2014\u00b0")
        self.from_lbl.setStyleSheet(MONO + "font-size:22px;color:#2ecc71;font-weight:bold;")
        right.addWidget(self.from_lbl)
        self.vor_cal = QDoubleSpinBox(); self.vor_cal.setRange(-180, 180)
        self.vor_cal.setSingleStep(0.5); self.vor_cal.setSuffix(" \u00b0 cal")
        self.vor_cal.valueChanged.connect(self._apply_cal)
        right.addWidget(self.vor_cal)
        self.btn_cal = QPushButton("Azzera su Tx"); self.btn_cal.clicked.connect(self.cal_on_tx)
        right.addWidget(self.btn_cal); right.addStretch(1)
        pl.addLayout(right)
        col.addWidget(ph)

        st = QGroupBox("Stabilit\u00e0 & distorsione"); sl = QVBoxLayout(st)
        self.stab_lbl = QLabel("\u2014"); self.stab_lbl.setStyleSheet(MONO)
        self.thd_lbl = QLabel("\u2014"); self.thd_lbl.setStyleSheet(MONO)
        sl.addWidget(self.stab_lbl); sl.addWidget(self.thd_lbl)
        self.trend = pg.PlotWidget(); self.trend.setMaximumHeight(110)
        self.trend.setLabel("left", "radiale \u00b0"); self.trend.showGrid(x=True, y=True, alpha=0.3)
        self.trend_curve = self.trend.plot(pen="#2ecc71")
        sl.addWidget(self.trend)
        col.addWidget(st)
        col.addStretch(1)
        self._last_from = 0.0
        return w

    # ----------------------------------------------------- colonna destra
    def _right(self):
        w = QWidget(); col = QVBoxLayout(w)

        # --- controlli di scala / display ---
        disp = QGroupBox("Display"); dl = QHBoxLayout(disp)
        self.y_top = QDoubleSpinBox(); self.y_top.setRange(-40, 20); self.y_top.setValue(5)
        self.y_top.setSuffix(" dBc"); self.y_top.valueChanged.connect(self._apply_scale)
        self.y_bot = QDoubleSpinBox(); self.y_bot.setRange(-160, -40); self.y_bot.setValue(-140)
        self.y_bot.setSuffix(" dBc"); self.y_bot.valueChanged.connect(self._apply_scale)
        self.x_max = QDoubleSpinBox(); self.x_max.setRange(500, 12500); self.x_max.setValue(12500)
        self.x_max.setSuffix(" Hz"); self.x_max.valueChanged.connect(self._apply_scale)
        self.avg = QSlider(Qt.Horizontal); self.avg.setRange(0, 95); self.avg.setValue(50)
        self.avg.setMaximumWidth(120)
        self.avg_lbl = QLabel("avg 0.50")
        self.avg.valueChanged.connect(lambda v: self.avg_lbl.setText(f"avg {v/100:.2f}"))
        self.mask_on = QCheckBox("Maschere"); self.mask_on.setChecked(True)
        self.mask_on.toggled.connect(self._refresh_mask_lines)
        self.btn_masks = QPushButton("Maschere\u2026"); self.btn_masks.clicked.connect(self.open_masks)
        for wdg in (QLabel("Y top:"), self.y_top, QLabel("Y bot:"), self.y_bot,
                    QLabel("X max:"), self.x_max, QLabel("Smooth:"), self.avg, self.avg_lbl,
                    self.mask_on, self.btn_masks):
            dl.addWidget(wdg)
        dl.addStretch(1)
        col.addWidget(disp)

        self.spec = pg.PlotWidget(title="Modulation Spectrum")
        self.spec.setLabel("bottom", "Hz"); self.spec.setLabel("left", "dBc")
        self.spec.showGrid(x=True, y=True, alpha=0.3)
        self.curve = self.spec.plot(pen="#e8d000")
        # riferimento portante a 0 dBc + marker dei picchi (stile R&S)
        self.carrier_line = pg.InfiniteLine(pos=0, angle=0,
                                            pen=pg.mkPen("#3aa0ff", style=Qt.DashLine))
        self.spec.addItem(self.carrier_line)
        self.carrier_txt = pg.TextItem("Carrier 0 dBc", color="#3aa0ff", anchor=(0, 1))
        self.carrier_txt.setPos(200, 0); self.spec.addItem(self.carrier_txt)
        self.mk30 = pg.TextItem("", color="#2ecc71", anchor=(0.5, 1))
        self.mk96 = pg.TextItem("", color="#e67e22", anchor=(0.5, 1))
        self.spec.addItem(self.mk30); self.spec.addItem(self.mk96)
        # maschere: punti di violazione + banner PASS/FAIL
        self.viol = pg.ScatterPlotItem(size=5, pen=None, brush=pg.mkBrush("#ff2d2d"))
        self.spec.addItem(self.viol)
        self.pf_txt = pg.TextItem("", anchor=(1, 0))
        self.pf_txt.setPos(SPEC_MAX, 0); self.spec.addItem(self.pf_txt)
        col.addWidget(self.spec, 1)
        self._apply_scale()
        self._refresh_mask_lines()
        col.addWidget(self._gen())
        return w

    def _gen(self):
        box = QGroupBox("Generatore VOR (Tx ciclico \u2014 solo loopback/carico fittizio)")
        v = QVBoxLayout(box)
        g = QGridLayout()
        self.gen_lo = QDoubleSpinBox(); self.gen_lo.setRange(108, 118)
        self.gen_lo.setDecimals(3); self.gen_lo.setValue(113.500); self.gen_lo.setSuffix(" MHz")
        self.tx_max = QDoubleSpinBox(); self.tx_max.setRange(-89, 0); self.tx_max.setValue(TX_MAX_DEFAULT)
        self.tx_max.setSuffix(" dB"); self.tx_max.valueChanged.connect(self._apply_tx_limit)
        self.gen_gain = QDoubleSpinBox(); self.gen_gain.setRange(-89, TX_MAX_DEFAULT)
        self.gen_gain.setValue(-30); self.gen_gain.setSuffix(" dB")
        self.gen_radial = QSlider(Qt.Horizontal); self.gen_radial.setRange(0, 359)
        self.gen_radial.setValue(90)
        self.gen_radial_lbl = QLabel("090\u00b0")
        self.gen_radial.valueChanged.connect(lambda v: self.gen_radial_lbl.setText(f"{v:03d}\u00b0"))
        self.gen_radial.sliderReleased.connect(self._retx)
        self.gen_ident = QLineEdit(); self.gen_ident.setPlaceholderText("ident (es. OK)")
        self.gen_ident.editingFinished.connect(self._retx)
        g.addWidget(QLabel("TX LO:"), 0, 0); g.addWidget(self.gen_lo, 0, 1)
        g.addWidget(QLabel("TX max (prot. RX):"), 0, 2); g.addWidget(self.tx_max, 0, 3)
        g.addWidget(QLabel("TX gain:"), 0, 4); g.addWidget(self.gen_gain, 0, 5)
        g.addWidget(QLabel("Radiale:"), 1, 0)
        g.addWidget(self.gen_radial, 1, 1, 1, 4); g.addWidget(self.gen_radial_lbl, 1, 5)
        g.addWidget(QLabel("Ident:"), 2, 0); g.addWidget(self.gen_ident, 2, 1, 1, 5)
        v.addLayout(g)
        # 'tone delete': accensione/spegnimento dei singoli componenti
        tones = QHBoxLayout()
        tones.addWidget(QLabel("Tone delete:"))
        self.t_var = QCheckBox("30 Hz"); self.t_sub = QCheckBox("9960")
        self.t_fm = QCheckBox("FM 30 Hz"); self.t_id = QCheckBox("Ident")
        for cb in (self.t_var, self.t_sub, self.t_fm, self.t_id):
            cb.setChecked(True); cb.toggled.connect(self._retx); tones.addWidget(cb)
        tones.addStretch(1)
        v.addLayout(tones)
        warn = QLabel("\u26a0 In loopback diretto su cavo, il TX entra nell'RX della Libre: "
                      "il tetto 'TX max' limita la potenza per non danneggiare il front-end RX.")
        warn.setStyleSheet("color:#e0a000;"); warn.setWordWrap(True); v.addWidget(warn)
        row = QHBoxLayout()
        self.btn_tx = QPushButton("Trasmetti"); self.btn_tx.setEnabled(False)
        self.btn_tx.clicked.connect(self.start_tx)
        self.btn_tx_stop = QPushButton("Stop Tx"); self.btn_tx_stop.setEnabled(False)
        self.btn_tx_stop.clicked.connect(self.stop_tx)
        row.addWidget(self.btn_tx); row.addWidget(self.btn_tx_stop)
        v.addLayout(row)
        self.log = QPlainTextEdit(); self.log.setReadOnly(True); self.log.setMaximumHeight(56)
        v.addWidget(self.log)
        return box

    # ----------------------------------------------------- scala / limiti
    def _apply_scale(self):
        self.spec.setYRange(self.y_bot.value(), self.y_top.value(), padding=0.0)
        self.spec.setXRange(0, self.x_max.value(), padding=0.0)
        self.carrier_txt.setPos(self.x_max.value() * 0.02, 0)

    def _apply_tx_limit(self):
        cap = self.tx_max.value()
        self.gen_gain.setMaximum(cap)
        if self.gen_gain.value() > cap:
            self.gen_gain.setValue(cap)

    # ----------------------------------------------------- maschere
    def _refresh_mask_lines(self):
        for ln in self._mask_lines:
            self.spec.removeItem(ln)
        self._mask_lines = []
        if not self.mask_on.isChecked():
            self.viol.setData([], []); self.pf_txt.setText("")
            return
        fx = np.linspace(0, SPEC_MAX, 600)
        for mk in self.masks.masks:
            if not mk.enabled:
                continue
            ln = self.spec.plot(fx, mk.limit_at(fx),
                                pen=pg.mkPen(mk.color, width=1, style=Qt.DashLine))
            self._mask_lines.append(ln)

    def open_masks(self):
        dlg = MaskDialog(self.masks, self._refresh_mask_lines, self)
        dlg.exec()
        self._refresh_mask_lines()

    # ----------------------------------------------------- scan / connect
    def scan(self):
        if self.backend_sel.currentText().startswith("UHD"):
            self._scan_uhd(); return
        found = scan_devices()
        if found and found[0][0] == "__error__":
            self.status.setText(found[0][1]); return
        self.uri.clear()
        for uri, desc in sorted(found, key=lambda kv: 0 if "usb" in kv[0] else 1):
            self.uri.addItem(uri); self.log.appendPlainText(f"[scan] {uri} ({desc})")
        if not found:
            self.uri.addItem("usb:"); self.status.setText("Nessun contesto IIO.")
        else:
            self.status.setText(f"{len(found)} contesti IIO trovati.")

    def _scan_uhd(self):
        self.uri.clear()
        found = uhd_find("")
        if found and isinstance(found[0], str) and found[0].startswith("__error__"):
            self.uri.addItem("")
            self.status.setText("UHD non disponibile (" + found[0][11:] + "). Installa uhd-host/python3-uhd.")
            return
        for d in found:
            self.uri.addItem(d)
            if hasattr(self, "log"):
                self.log.appendPlainText(f"[uhd] {d}")
        if not found:
            self.uri.addItem("")
        self.status.setText(f"{len(found)} USRP rilevate.")

    def connect_sdr(self):
        try:
            if self.backend_sel.currentText().startswith("Sim"):
                from backend import SimBackend
                self.backend = SimBackend(sample_rate=SDR_FS, chunk_time=0.25)
            elif self.backend_sel.currentText().startswith("UHD"):
                from backend import UhdBackend
                self.backend = UhdBackend(args=self.uri.currentText(),
                                          channel=self.chan.currentIndex(),
                                          sample_rate=SDR_FS, chunk_time=0.25)
            else:
                from backend import PyadiBackend
                self.backend = PyadiBackend(uri=self.uri.currentText(),
                                            channel=self.chan.currentIndex(),
                                            sample_rate=SDR_FS, chunk_time=0.25)
            self.backend.open()
        except Exception as e:
            self.status.setText(f"Errore connessione: {e}"); return
        self.btn_conn.setEnabled(False); self.btn_disc.setEnabled(True)
        self.btn_start.setEnabled(True); self.btn_tx.setEnabled(True)
        self.status.setText(f"Connesso: {self.uri.currentText()}")

    def disconnect_sdr(self):
        self.stop(); self.stop_tx()
        if self.backend:
            self.backend.close(); self.backend = None
        self.btn_conn.setEnabled(True); self.btn_disc.setEnabled(False)
        self.btn_start.setEnabled(False); self.btn_tx.setEnabled(False)
        self.status.setText("Disconnesso.")

    # ----------------------------------------------------- analisi
    def start(self):
        if self.backend is None:
            return
        self.stop(); self._avg = None; self._hist.clear()
        try:
            gain = "auto" if self.agc.isChecked() else self.gain.value()
            is_sim = self.backend_sel.currentText().startswith("Sim")
            self.backend.configure_rx(self.rx_lo.value() * 1e6, gain,
                                      0.0 if is_sim else IF_OFFSET)
        except Exception as e:
            self.status.setText(f"Errore RX: {e}"); return
        self.worker = VORWorker(self.backend, self.vor_type.currentText(),
                                self.vor_cal.value())
        self.worker.measurement.connect(self.on_meas)
        self.worker.error.connect(lambda s: self.status.setText("RX: " + s))
        self.worker.start()
        self.btn_stop.setEnabled(True)
        self.status.setText("Misura VOR in corso (finestra 1 s, aggiorn. ~4/s)\u2026")

    def stop(self):
        if self.worker:
            self.worker.stop(); self.worker.wait(2500); self.worker = None
        self.btn_stop.setEnabled(False)

    # ----------------------------------------------------- update risultati
    def on_meas(self, m):
        self.rf_freq.setText(f"{self.rx_lo.value():.6f} MHz")
        self.car_off.setText(f"{m.carrier_offset:+.2f} Hz")
        ov = getattr(m, "overload", False)
        self.rf_lvl.setText(f"{m.rf_level_dbfs:.1f} dBFS" + ("  \u26a0 OVLD!" if ov else ""))
        self.rf_lvl.setStyleSheet(MONO + ("color:#e74c3c;font-weight:bold;" if ov
                                          else "color:#9ab;"))
        ok30 = m.am30_depth >= MIN_DEPTH
        self.table.item(0, 0).setText(f"{m.am30_depth*100:.2f} %")
        self.table.item(0, 1).setText(f"{m.am30_freq:.3f} Hz" if ok30 else "\u2014")
        self.table.item(1, 0).setText(f"{m.am9960_depth*100:.2f} %")
        self.table.item(1, 1).setText(f"{m.am9960_freq:.3f} Hz")
        self.table.item(2, 0).setText(f"{m.fm30_dev:.3f} Hz")
        self.table.item(2, 1).setText(f"{m.fm30_freq:.3f} Hz" if ok30 else "\u2014")
        self.table.item(3, 0).setText(f"{m.ident_depth*100:.2f} %")
        ident_txt = getattr(m, "ident_text", "")
        self.table.item(3, 1).setText(f"{m.ident_freq:.0f} Hz" + (f"  \u201c{ident_txt}\u201d" if ident_txt else ""))
        self.table.item(4, 0).setText(f"{m.from_phase:.3f} deg" if ok30 else "\u2014")
        self._last_from = m.from_phase
        self._bearing_ok = ok30
        self._update_bearing_label()

        # --- stabilita' (statistiche radiale) e distorsione ---
        self.thd_lbl.setText(f"THD 30 Hz: {m.am30_thd*100:.3f} %")
        if ok30:
            self._hist.append(m.from_phase)
        if len(self._hist) >= 2:
            a = np.array(self._hist)
            ar = np.radians(a)
            mean = np.degrees(np.arctan2(np.mean(np.sin(ar)), np.mean(np.cos(ar)))) % 360.0
            dev = ((a - mean + 180) % 360) - 180        # scarto centrato
            self.stab_lbl.setText(
                f"radiale: media {mean:.2f}\u00b0  \u03c3 {np.std(dev):.3f}\u00b0  "
                f"pk-pk {np.ptp(dev):.3f}\u00b0  (n={len(a)})")
            self.trend_curve.setData(np.arange(len(dev)), dev + mean)

        # video averaging (smooth) sulla traccia in dB
        s = self.avg.value() / 100.0
        if self._avg is None or len(self._avg) != len(m.spec_db):
            self._avg = m.spec_db
        else:
            self._avg = s * self._avg + (1 - s) * m.spec_db
        sel = m.spec_freqs <= SPEC_MAX
        self.curve.setData(m.spec_freqs[sel], self._avg[sel])

        # --- valutazione maschere in tempo reale ---
        if self.mask_on.isChecked() and self.masks.masks:
            ok, viol, nv = self.masks.evaluate(m.spec_freqs, self._avg, SPEC_MAX)
            self.viol.setData(m.spec_freqs[viol], self._avg[viol])
            if ok:
                self.pf_txt.setText("PASS", color="#2ecc71")
            else:
                self.pf_txt.setText(f"FAIL ({nv})", color="#ff2d2d")
            self.pf_txt.setPos(SPEC_MAX, self.y_top.value())
        else:
            self.viol.setData([], []); self.pf_txt.setText("")

        # marker dei picchi (30 Hz e 9960)
        f = m.spec_freqs
        i30 = np.argmin(np.abs(f - 30)); i96 = np.argmin(np.abs(f - m.am9960_freq))
        self.mk30.setText(f"30 Hz\n{self._avg[i30]:.0f} dBc")
        self.mk30.setPos(30, self._avg[i30])
        self.mk96.setText(f"9.96k\n{self._avg[i96]:.0f} dBc")
        self.mk96.setPos(m.am9960_freq, self._avg[i96])

    def _update_bearing_label(self, *_):
        val = self._last_from
        if self.fromto.currentText() == "TO":
            val = (val + 180.0) % 360.0
        self.row_labels[4] = f"{self.fromto.currentText()} Phase"
        self.table.setVerticalHeaderLabels(self.row_labels)
        if getattr(self, "_bearing_ok", True):
            self.from_lbl.setText(f"{val:.2f}\u00b0"); self.compass.set(val)
        else:
            self.from_lbl.setText("\u2014\u00b0")

    # ----------------------------------------------------- calibrazione
    def _apply_cal(self):
        if self.worker:
            self.worker.phase_offset = self.vor_cal.value()

    def cal_on_tx(self):
        target = float(self.gen_radial.value())
        delta = ((target - self._last_from + 180) % 360) - 180
        self.vor_cal.setValue(self.vor_cal.value() + delta)
        self.status.setText(f"Calibrato: offset {self.vor_cal.value():+.1f}\u00b0")

    # ----------------------------------------------------- generatore
    def _retx(self):
        if self.backend is not None and self.btn_tx_stop.isEnabled():
            self.start_tx(log=False)

    def start_tx(self, log=True):
        from vor_gen import gen_vor, ident_buffer_dur
        if self.backend is None:
            return
        g = min(self.gen_gain.value(), self.tx_max.value())   # clamp di sicurezza
        ident = self.gen_ident.text().strip()
        dur = ident_buffer_dur(ident) if (ident and self.t_id.isChecked()) else 1.0
        iq = gen_vor(self.gen_radial.value(), SDR_FS, dur,
                     ident=ident,
                     var_on=self.t_var.isChecked(), sub_on=self.t_sub.isChecked(),
                     fm_on=self.t_fm.isChecked(), ident_on=self.t_id.isChecked())
        try:
            self.backend.configure_tx(self.gen_lo.value() * 1e6, g)
            self.backend.transmit_cyclic(iq)
            self.btn_tx.setEnabled(False); self.btn_tx_stop.setEnabled(True)
            if log:
                self.log.appendPlainText(f"Tx radiale {self.gen_radial.value()}\u00b0 "
                                         f"@ {self.gen_lo.value():.3f} MHz, gain {g:.0f} dB")
        except Exception as e:
            self.log.appendPlainText(f"Errore Tx: {e}")

    def stop_tx(self):
        if self.backend:
            self.backend.stop_tx()
        self.btn_tx.setEnabled(self.backend is not None)
        self.btn_tx_stop.setEnabled(False)

    def closeEvent(self, ev):
        self.disconnect_sdr(); ev.accept()
