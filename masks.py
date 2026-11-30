"""
masks.py — maschere (limit line) per il modulation spectrum.

Una maschera e' una spezzata freq->dBc valutata in tempo reale contro la traccia:
  - 'upper': la traccia deve stare SOTTO il limite (limite spurie/rumore)
  - 'lower': la traccia deve stare SOPRA il limite (presenza toni attesi)
PASS se nessun punto (entro lo span) viola la maschera.
"""
from __future__ import annotations
import json
import numpy as np
from dataclasses import dataclass, field, asdict

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QListWidget, QPushButton, QLabel,
    QLineEdit, QComboBox, QCheckBox, QTableWidget, QTableWidgetItem,
    QHeaderView, QFileDialog, QWidget, QFormLayout,
)


@dataclass
class Mask:
    name: str = "Maschera"
    kind: str = "upper"          # 'upper' | 'lower'
    enabled: bool = True
    color: str = "#e74c3c"
    points: list = field(default_factory=lambda: [[0.0, -40.0], [12500.0, -40.0]])

    def _xy(self):
        pts = sorted(self.points, key=lambda p: p[0])
        fx = np.array([p[0] for p in pts], float)
        fy = np.array([p[1] for p in pts], float)
        return fx, fy

    def limit_at(self, freqs):
        fx, fy = self._xy()
        return np.interp(freqs, fx, fy, left=fy[0], right=fy[-1])

    def violations(self, freqs, trace_db):
        lim = self.limit_at(freqs)
        viol = (trace_db > lim) if self.kind == "upper" else (trace_db < lim)
        return viol, lim


class MaskManager:
    def __init__(self, masks=None):
        self.masks = masks or []

    def evaluate(self, freqs, trace_db, f_max=None):
        """Ritorna (pass: bool, combined_violations: bool array, n_viol: int)."""
        in_span = np.ones(len(freqs), bool) if f_max is None else (freqs <= f_max)
        combined = np.zeros(len(freqs), bool)
        ok = True
        for mk in self.masks:
            if not mk.enabled:
                continue
            v, _ = mk.violations(freqs, trace_db)
            v &= in_span
            combined |= v
            if v.any():
                ok = False
        return ok, combined, int(np.count_nonzero(combined))

    def to_json(self):
        return json.dumps([asdict(m) for m in self.masks], indent=2)

    def load_json(self, text):
        self.masks = [Mask(**d) for d in json.loads(text)]


def _upper_from_windows(baseline, windows, f_max=12500.0, allow=5.0):
    """Costruisce una maschera 'upper' con un baseline e finestre 'passa-tono'."""
    pts = [[0.0, baseline]]
    for f_lo, f_hi in sorted(windows):
        pts += [[f_lo - 1, baseline], [f_lo, allow], [f_hi, allow], [f_hi + 1, baseline]]
    pts += [[f_max, baseline]]
    return pts


def default_vor_masks():
    """Maschere di partenza per il VOR."""
    spur = Mask(
        name="Limite spurie (-45 dBc)", kind="upper", color="#e74c3c",
        points=_upper_from_windows(
            -45.0, [(0, 120), (900, 1140), (9360, 10560)]))
    tones = Mask(
        name="Presenza toni (lower)", kind="lower", enabled=False, color="#3aa0ff",
        points=[[20, -25], [40, -25], [9360, -25], [10560, -25]])
    return [spur, tones]


# --------------------------------------------------------------------------
class MaskDialog(QDialog):
    """Editor delle maschere. Le modifiche aggiornano il grafico via on_change."""
    def __init__(self, manager: MaskManager, on_change, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Maschere \u2014 Modulation Spectrum")
        self.resize(560, 440)
        self.mgr = manager
        self.on_change = on_change

        lay = QHBoxLayout(self)
        # lista maschere
        left = QVBoxLayout()
        self.list = QListWidget(); self.list.currentRowChanged.connect(self._select)
        left.addWidget(self.list)
        br = QHBoxLayout()
        for txt, fn in (("+", self._add), ("\u2212", self._remove), ("Dup", self._dup)):
            b = QPushButton(txt); b.clicked.connect(fn); br.addWidget(b)
        left.addLayout(br)
        io = QHBoxLayout()
        b1 = QPushButton("Carica\u2026"); b1.clicked.connect(self._load)
        b2 = QPushButton("Salva\u2026"); b2.clicked.connect(self._save)
        io.addWidget(b1); io.addWidget(b2)
        left.addLayout(io)
        lw = QWidget(); lw.setLayout(left); lw.setMaximumWidth(220)
        lay.addWidget(lw)

        # editor maschera selezionata
        right = QVBoxLayout()
        form = QFormLayout()
        self.name = QLineEdit(); self.name.editingFinished.connect(self._apply_meta)
        self.kind = QComboBox(); self.kind.addItems(["upper", "lower"])
        self.kind.currentTextChanged.connect(self._apply_meta)
        self.en = QCheckBox("Attiva"); self.en.toggled.connect(self._apply_meta)
        form.addRow("Nome:", self.name); form.addRow("Tipo:", self.kind)
        form.addRow("", self.en)
        right.addLayout(form)
        right.addWidget(QLabel("Punti (Hz, dBc):"))
        self.tbl = QTableWidget(0, 2)
        self.tbl.setHorizontalHeaderLabels(["Freq (Hz)", "Limite (dBc)"])
        self.tbl.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.tbl.itemChanged.connect(self._apply_points)
        right.addWidget(self.tbl)
        rr = QHBoxLayout()
        ba = QPushButton("Aggiungi punto"); ba.clicked.connect(self._add_row)
        bd = QPushButton("Elimina punto"); bd.clicked.connect(self._del_row)
        rr.addWidget(ba); rr.addWidget(bd)
        right.addLayout(rr)
        bc = QPushButton("Chiudi"); bc.clicked.connect(self.accept)
        right.addWidget(bc)
        lay.addLayout(right)

        self._refresh_list()
        if self.mgr.masks:
            self.list.setCurrentRow(0)

    # ---- helpers ----
    def _cur(self):
        i = self.list.currentRow()
        return self.mgr.masks[i] if 0 <= i < len(self.mgr.masks) else None

    def _refresh_list(self):
        self.list.blockSignals(True)
        self.list.clear()
        for m in self.mgr.masks:
            self.list.addItem(("\u2713 " if m.enabled else "  ") + m.name)
        self.list.blockSignals(False)

    def _select(self, _):
        m = self._cur()
        if not m:
            return
        self.name.setText(m.name)
        self.kind.blockSignals(True); self.kind.setCurrentText(m.kind); self.kind.blockSignals(False)
        self.en.blockSignals(True); self.en.setChecked(m.enabled); self.en.blockSignals(False)
        self._load_table(m)

    def _load_table(self, m):
        self.tbl.blockSignals(True)
        self.tbl.setRowCount(len(m.points))
        for r, (f, d) in enumerate(m.points):
            self.tbl.setItem(r, 0, QTableWidgetItem(f"{f:.1f}"))
            self.tbl.setItem(r, 1, QTableWidgetItem(f"{d:.1f}"))
        self.tbl.blockSignals(False)

    def _apply_meta(self):
        m = self._cur()
        if not m:
            return
        m.name = self.name.text(); m.kind = self.kind.currentText()
        m.enabled = self.en.isChecked()
        self._refresh_list(); self.on_change()

    def _apply_points(self):
        m = self._cur()
        if not m:
            return
        pts = []
        for r in range(self.tbl.rowCount()):
            try:
                f = float(self.tbl.item(r, 0).text())
                d = float(self.tbl.item(r, 1).text())
                pts.append([f, d])
            except (ValueError, AttributeError):
                continue
        if pts:
            m.points = pts; self.on_change()

    def _add_row(self):
        self.tbl.insertRow(self.tbl.rowCount())
        r = self.tbl.rowCount() - 1
        self.tbl.setItem(r, 0, QTableWidgetItem("0.0"))
        self.tbl.setItem(r, 1, QTableWidgetItem("-40.0"))

    def _del_row(self):
        r = self.tbl.currentRow()
        if r >= 0:
            self.tbl.removeRow(r); self._apply_points()

    def _add(self):
        self.mgr.masks.append(Mask(name=f"Maschera {len(self.mgr.masks)+1}"))
        self._refresh_list(); self.list.setCurrentRow(len(self.mgr.masks) - 1); self.on_change()

    def _remove(self):
        i = self.list.currentRow()
        if 0 <= i < len(self.mgr.masks):
            del self.mgr.masks[i]; self._refresh_list(); self.on_change()

    def _dup(self):
        m = self._cur()
        if m:
            import copy
            nm = copy.deepcopy(m); nm.name += " (copia)"
            self.mgr.masks.append(nm); self._refresh_list(); self.on_change()

    def _save(self):
        fn, _ = QFileDialog.getSaveFileName(self, "Salva maschere", "masks.json",
                                            "JSON (*.json)")
        if fn:
            with open(fn, "w") as f:
                f.write(self.mgr.to_json())

    def _load(self):
        fn, _ = QFileDialog.getOpenFileName(self, "Carica maschere", "",
                                            "JSON (*.json)")
        if fn:
            with open(fn) as f:
                self.mgr.load_json(f.read())
            self._refresh_list()
            if self.mgr.masks:
                self.list.setCurrentRow(0)
            self.on_change()
