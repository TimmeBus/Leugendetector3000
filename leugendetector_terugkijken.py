#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Leugendetector 3000 - PROGRAMMA 2: TERUGKIJKEN
==============================================
Opent een sessie (de ruwe map van het opnameprogramma, of de bijgesneden map van leugendetector_bewerken.py)
met dezelfde tabbladen als tijdens de afname:

  Tijdlijn     alle gebeurtenissen; klik op een regel om in de grafiek erheen te springen
  Grafieken    de polygraaf met alle metingen (scrollen, zoomen, hover)
  Stem         volume en toonhoogte over de hele sessie
  Resultaten   afwijking per meting en per vraag (klik een vraag voor haar waarden)
  Vergelijken  matrix: alle metingen x alle vragen, rood/groen t.o.v. de controlevragen
  Extern       ingevoerde externe metingen; hier kun je er achteraf ook nog bij voegen (CSV)
  Klassiek     polygraaf met alleen hartslag, huidgeleiding en bloeddruk

Bediening: in de grafiek scrollen = tijd verschuiven, Ctrl/Cmd + scrollen of de knoppen = in- en uitzoomen (10 s tot de
hele sessie), onder de grafiek staat een schuifbalk. In de tabellen: Ctrl/Cmd + plus en min = tekst groter/kleiner.

Gebruik (leugendetector3000.py moet in dezelfde map staan):
  python leugendetector_terugkijken.py logs/ExperimentMarijn
  python leugendetector_terugkijken.py logs/testJan_20261125_163003
  python leugendetector_terugkijken.py logs/ExperimentMarijn --tekst      # zonder venster: alleen de tabellen in de terminal
"""
import argparse
import contextlib
import csv
import io
import json
import os
import shutil
import sys
import wave

import numpy as np

try:
    import leugendetector3000 as L
    from leugendetector_vakken import Antwoordvakken
except ImportError:
    sys.exit("leugendetector3000.py en leugendetector_vakken.py moeten in dezelfde map staan als dit bestand.")

QtCore, QtGui, QtWidgets, pg = L.QtCore, L.QtGui, L.QtWidgets, L.pg

try:                                              # geluid afspelen is optioneel (zie leugendetector_geluid_toevoegen.py)
    from PyQt6.QtMultimedia import QMediaPlayer, QAudioOutput
except Exception:
    QMediaPlayer = QAudioOutput = None


# ----------------------------------------------------------------------
# Rekenwerk (zonder venster): vragen.csv -> Rec's -> afwijking. Zelfde berekening als live en als --analyse.
# ----------------------------------------------------------------------
def laad_recs(folder):
    recs = []
    with open(os.path.join(folder, "vragen.csv"), newline="") as fh:
        for row in csv.DictReader(fh):
            vals = {k: (float(row[k]) if row.get(k) not in (None, "") else None) for k in L.METING if k in row}
            recs.append(L.Rec(int(row["id"]), row["soort"], row["notitie"], row["ok"] == "1", vals, float(row["venster_s"])))
    return recs


def beschikbare_metingen(recs):
    """Metingen waar in deze sessie minstens één waarde van is (anders is een rij in de tabel leeg)."""
    return {k for k in L.METING if any(r.values.get(k) is not None for r in recs)}


def rekenen(recs, enabled):
    return L.compute_deviation(recs, enabled)


def lees_verschuiving(folder):
    try:
        with open(os.path.join(folder, "sync_extern.json")) as fh:
            return float(json.load(fh).get("verschuiving_s", 0.0))
    except (OSError, ValueError):
        return 0.0


def verschuif_extern(folder, offset):
    """Zet de externe metingen en het externe geluid (audio_extern.wav) 'offset' seconden later (negatief = eerder), gerekend
    vanaf het origineel. De eerste keer wordt van beide een kopie bewaard (extern_origineel.csv, audio_extern_origineel.wav),
    zodat een verschuiving van 0 alles terugzet en je nooit dubbel verschuift. Daarna worden de externe waarden per vraag, tijdlijn.txt, analyse.csv en
    samenvatting.txt opnieuw gemaakt. -> (aantal metingen verschoven, aantal buiten de sessie gevallen, geluid verschoven?)"""
    ext, ext_o = os.path.join(folder, "extern.csv"), os.path.join(folder, "extern_origineel.csv")
    n_ok = n_weg = 0
    if os.path.exists(ext):
        if not os.path.exists(ext_o):
            shutil.copyfile(ext, ext_o)
        with open(ext_o, newline="") as fh:
            rd = csv.DictReader(fh)
            kop, rijen = list(rd.fieldnames), list(rd)
        nieuw = []
        for r in rijen:
            t = float(r["t"]) + offset
            if t < 0:
                n_weg += 1                           # valt vóór het begin van de sessie
                continue
            r = dict(r)
            r["t"] = "%.3f" % t
            nieuw.append(r)
        n_ok = len(nieuw)
        with open(ext + ".tmp", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=kop)
            w.writeheader()
            w.writerows(nieuw)
        os.replace(ext + ".tmp", ext)
    geluid = False
    aud, aud_o = os.path.join(folder, "audio_extern.wav"), os.path.join(folder, "audio_extern_origineel.wav")
    if os.path.exists(aud):
        if not os.path.exists(aud_o):
            shutil.copyfile(aud, aud_o)
        with wave.open(aud_o) as w:
            par, frames = w.getparams(), w.readframes(w.getnframes())
        bps = par.sampwidth * par.nchannels
        n = int(round(offset * par.framerate)) * bps
        if n >= 0:
            data = (b"\0" * n + frames)[:len(frames)]
        else:
            data = (frames[-n:] + b"\0" * (-n))[:len(frames)]
        with wave.open(aud + ".tmp", "wb") as w:
            w.setparams(par)
            w.writeframes(data)
        os.replace(aud + ".tmp", aud)
        geluid = True
    with open(os.path.join(folder, "sync_extern.json"), "w") as fh:
        json.dump({"verschuiving_s": offset}, fh)
    # Alles wat van de externe metingen afhangt opnieuw: vragen.csv (externe kolommen), analyse.csv, samenvatting.txt, tijdlijn.txt.
    Antwoordvakken(folder, L.FileData(folder)).opslaan()
    marks = []
    with open(os.path.join(folder, "markers.csv"), newline="") as fh:
        for r in csv.DictReader(fh):
            try:
                marks.append((float(r["t"]), r["type"], r.get("a", ""), r.get("b", "")))
            except (ValueError, KeyError):
                pass
    entries = []
    if os.path.exists(ext):
        with open(ext, newline="") as fh:
            for r in csv.DictReader(fh):
                e = L.ExtEntry(int(r["id"]), float(r["t"]), r["kanaal"], float(r["waarde1"]),
                               float(r["waarde2"]) if r.get("waarde2") else None,
                               float(r["camera_hr"]) if r.get("camera_hr") else None)
                e.deleted, e.orig = r.get("status") == "verwijderd", r.get("oorspronkelijk") or None
                entries.append(e)
    L.write_timeline_file(os.path.join(folder, "tijdlijn.txt"), marks, L.ext_tuples(entries))
    return n_ok, n_weg, geluid


def z_rgb(z):
    """Zelfde kleurschaal als dev_color in het hoofdprogramma (groen -> geel -> rood), maar als (r, g, b) zonder Qt."""
    if z is None:
        return (222, 222, 222)
    a = min(abs(z) / 3.0, 1.0)
    if a < 0.5:
        c0, c1, tt = (60, 180, 75), (235, 200, 50), a / 0.5
    else:
        c0, c1, tt = (235, 200, 50), (225, 50, 50), (a - 0.5) / 0.5
    return tuple(int(c0[i] + (c1[i] - c0[i]) * tt) for i in range(3))


def exporteer_xlsx(pad, dev, recs, vakken, titel, oorspronkelijk=False):
    """Schrijft de vergelijkingstabel naar een Excel-bestand, met dezelfde kleuren als op het scherm.
    Blad 'Vergelijking': metingen x vragen (z-waarden, getallen) + TOTAALSCORE. Blad 'Vragen': wat er bij elke vraag hoort.
    Blad 'Uitleg': hoe je de tabel leest."""
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
        from openpyxl.utils import get_column_letter
    except ImportError:
        raise RuntimeError("Excel-export heeft openpyxl nodig. Installeer het met:  pip install openpyxl")
    goed = [r for r in recs if r.ok]
    keys = list(dev["ref"])
    if not dev["ready"] or not goed or not keys:
        raise RuntimeError("Er is nog geen vergelijking: te weinig afgeronde vragen (nodig: %d controle en %d irrelevant)." % (
            dev["need_ctrl"], dev["need_irr"]))
    hex_ = lambda c: "%02X%02X%02X" % c
    vul = lambda c: PatternFill("solid", start_color=hex_(c), end_color=hex_(c))
    dun = Side(style="thin", color="BBBBBB")
    rand = Border(left=dun, right=dun, top=dun, bottom=dun)
    wb = Workbook()
    ws = wb.active
    ws.title = "Vergelijking"
    ws["A1"] = titel
    ws["A1"].font = Font(bold=True, size=14)
    kop = 3
    ws.cell(kop, 1, "Meting")
    ws.cell(kop, 2, "Controle (ref.)")
    for c, q in enumerate(goed, start=3):
        ws.cell(kop, c, "#%d %s%s" % (q.id, q.kind, " *" if (not oorspronkelijk and vakken.gewijzigd(q.id)) else ""))
    for c in range(1, len(goed) + 3):
        cel = ws.cell(kop, c)
        cel.font = Font(bold=True, color="FFFFFF")
        cel.alignment = Alignment(horizontal="center", wrap_text=True)
        cel.border = rand
        col = L.KIND_COL[goed[c - 3].kind] if c >= 3 else (90, 90, 90)
        cel.fill = vul(col)
    for r, k in enumerate(keys, start=kop + 1):
        ws.cell(r, 1, L.METING[k]["label"]).border = rand
        refc = ws.cell(r, 2, float(dev["ref"][k]))
        refc.border = rand
        refc.number_format = "General"
        for c, q in enumerate(goed, start=3):
            z = dev["z"].get(q.id, {}).get(k)
            cel = ws.cell(r, c, None if z is None else float(z))
            if z is None:
                cel.value = "--"
            else:
                cel.number_format = '+0.0;-0.0;0.0'
            cel.fill = vul(z_rgb(z))
            cel.alignment = Alignment(horizontal="center")
            cel.border = rand
    rt = kop + len(keys) + 1
    ws.cell(rt, 1, "TOTAALSCORE").font = Font(bold=True)
    ws.cell(rt, 1).border = rand
    ws.cell(rt, 2).border = rand
    for c, q in enumerate(goed, start=3):
        sc = dev["score"].get(q.id)
        cel = ws.cell(rt, c, "--" if sc is None else float(sc))
        if sc is not None:
            cel.number_format = "0.00"
        cel.font = Font(bold=True)
        cel.fill = vul(z_rgb(sc))
        cel.alignment = Alignment(horizontal="center")
        cel.border = rand
    ws.column_dimensions["A"].width = 38
    ws.column_dimensions["B"].width = 16
    for c in range(3, len(goed) + 3):
        ws.column_dimensions[get_column_letter(c)].width = 9
    ws.freeze_panes = ws.cell(kop + 1, 3)
    wq = wb.create_sheet("Vragen")
    wq.append(["#", "Soort", "Notitie", "Antwoord (s)", "Totaalscore", "Telt mee", "Opmerking"])
    for c in range(1, 8):
        wq.cell(1, c).font = Font(bold=True)
    for q in recs:
        opm = []
        if not oorspronkelijk:
            if q.id in vakken.weg:
                opm.append("verwijderd")
            if vakken.gewijzigd(q.id):
                opm.append("antwoordvak aangepast")
        if not q.ok and q.id not in vakken.weg:
            opm.append("niet afgerond (antwoord te kort of ontbreekt)")
        sc = dev["score"].get(q.id) if dev["ready"] else None
        wq.append([q.id, L.KIND_NAME[q.kind], q.note, round(q.win_s, 2), None if sc is None else round(sc, 2),
                   "ja" if q.ok else "nee", ", ".join(opm)])
    for letter, w in zip("ABCDEFG", (5, 12, 34, 13, 12, 9, 40)):
        wq.column_dimensions[letter].width = w
    wu = wb.create_sheet("Uitleg")
    for regel in (
        titel,
        "",
        "Elke cel is een z-waarde: hoeveel een vraag afwijkt van het gemiddelde van de controlevragen, in eenheden van de normale spreiding.",
        "Groen = zoals bij controle, geel = enigszins afwijkend, rood = sterk afwijkend (3 of meer). + = hoger dan controle, - = lager.",
        "Kolom 'Controle (ref.)' is het gemiddelde van de controlevragen. De spreiding is geschat uit de controle- en irrelevante vragen samen.",
        "TOTAALSCORE = gemiddelde van de absolute z-waarden van die vraag (plafond 4 per meting; minstens 3 metingen nodig).",
        "'--' = geen betrouwbare meting bij die vraag.",
        "Een * achter een vraag betekent dat het antwoordvak is aangepast." if not oorspronkelijk else
        "Dit is de oorspronkelijke versie: de antwoordvakken en vragen zoals tijdens de sessie, zonder aanpassingen of verwijderde vragen.",
    ):
        wu.append([regel])
    wu.column_dimensions["A"].width = 130
    wu["A1"].font = Font(bold=True)
    wb.save(pad)


def tekst_overzicht(folder):
    """Dezelfde tabel als --analyse, zonder bestanden te overschrijven."""
    buf = io.StringIO()
    # run_analysis schrijft analyse.csv in de map; de inhoud is gelijk aan wat er al stond (zelfde berekening).
    with contextlib.redirect_stdout(buf):
        L.run_analysis(folder)
    return buf.getvalue()


# ----------------------------------------------------------------------
# Venster
# ----------------------------------------------------------------------
class ChartPage(QtWidgets.QWidget):
    """Een polygraaf-grafiek met schuifbalk eronder."""

    def __init__(self, data, enabled, fixed_keys=None, width_s=30.0):
        super().__init__()
        self.data = data
        self.chart = L.PolyChart(data, enabled, width_s=width_s, fixed_keys=fixed_keys)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.chart, 1)
        self.scroll = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.scroll.setRange(0, 1000)
        self.scroll.valueChanged.connect(self._slider)
        lay.addWidget(self.scroll)
        self._sync = False
        self.chart.range_cb = self._range
        self.chart.set_x(data.t_start(), data.t_start() + width_s)

    def _range(self, x0, x1):
        total = max(self.data.t_end() - self.data.t_start(), 1e-6)
        span = max(total - (x1 - x0), 1e-6)
        self._sync = True
        self.scroll.setValue(int(np.clip((x0 - self.data.t_start()) / span, 0, 1) * 1000))
        self._sync = False

    def _slider(self, v):
        if self._sync:
            return
        total = self.data.t_end() - self.data.t_start()
        w = self.chart.width_s
        x0 = self.data.t_start() + max(total - w, 0.0) * v / 1000.0
        self.chart.set_x(x0, x0 + w, user=True)

    def jump_time(self, t):
        w = self.chart.width_s
        self.chart.set_x(t - w / 2.0, t + w / 2.0, user=True, animate=True)

    def jump_span(self, a, b):
        w = max(b - a + 4.0, 10.0)
        self.chart.set_x(a - 2.0, a - 2.0 + w, user=True, animate=True)


def _tabel(kolommen, stretch=None):
    t = QtWidgets.QTableWidget(0, len(kolommen))
    t.setHorizontalHeaderLabels(kolommen)
    if stretch is not None:
        t.horizontalHeader().setSectionResizeMode(stretch, QtWidgets.QHeaderView.ResizeMode.Stretch)
    t.verticalHeader().setVisible(False)
    t.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
    t.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
    return t


def _cel(text, z=None, kleur=None, wit=False):
    item = QtWidgets.QTableWidgetItem(text)
    if z is not None:
        item.setBackground(QtGui.QBrush(L.dev_color(z)))
        item.setForeground(QtGui.QBrush(QtGui.QColor(0, 0, 0)))
    if kleur is not None:
        item.setBackground(QtGui.QBrush(QtGui.QColor(*kleur)))
        if wit:
            item.setForeground(QtGui.QBrush(QtGui.QColor(255, 255, 255)))
    return item


class TerugkijkVenster(QtWidgets.QMainWindow):
    def __init__(self, folder):
        super().__init__()
        self.folder = folder
        self.font_pt = 0
        self.setWindowTitle("Leugendetector 3000 - terugkijken: " + os.path.basename(os.path.normpath(folder)))
        self.resize(1500, 900)
        self.enabled = L.standaard_aan()
        self.sel_id = None                        # gekozen vraag op het tabblad Resultaten
        for tekens, fn in (("Ctrl++", lambda: self._zoom(1)), ("Ctrl+=", lambda: self._zoom(1)), ("Ctrl+-", lambda: self._zoom(-1))):
            sc = QtGui.QShortcut(QtGui.QKeySequence(tekens), self)
            sc.activated.connect(fn)
        self.laden()

    # ---- alles (opnieuw) inlezen en opbouwen -------------------------------------------------------
    def laden(self):
        if getattr(self, "speler", None) is not None:
            self.speler.stop()
        huidig = self.tabs.currentIndex() if hasattr(self, "tabs") else 0
        self.data = L.FileData(self.folder)
        self.vakken = Antwoordvakken(self.folder, self.data)
        self.spans_orig = list(self.data.a_spans)
        self.vak_id = None
        self.sel_q = None                         # gekozen vraag (voor verwijderen)
        self.recs = self.vakken.recs()
        self._vakken_naar_grafiek()
        self.avail = beschikbare_metingen(self.recs)
        self.tabs = QtWidgets.QTabWidget()
        self.setCentralWidget(self.tabs)
        self._bouw_tijdlijn()
        self._bouw_grafieken()
        self._bouw_stem()
        self._bouw_resultaten()
        self._bouw_vergelijken()
        self._bouw_extern()
        self._bouw_klassiek()
        self._bouw_vergelijken_orig()
        self.tabs.setCurrentIndex(min(huidig, self.tabs.count() - 1))
        self.herbereken()

    # ---- tabbladen ---------------------------------------------------------------------------------
    def _bouw_tijdlijn(self):
        self.tl = L.TimelineList(self._spring_naar)
        self.tl.set_marks(self.data.markers, self.data.extern)
        self.tabs.addTab(self.tl, "Tijdlijn")

    def _bouw_grafieken(self):
        self.page = ChartPage(self.data, set(self.enabled))
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        rij = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton("Metingen kiezen...")
        b.clicked.connect(self.kies_metingen)
        rij.addWidget(b)
        self.vraag_box = QtWidgets.QComboBox()
        self.vraag_box.addItem("Kies een vraag (springen + antwoordvak aanpassen)...", None)
        for a, b_, kind, qid in sorted(self.data.q_spans):
            note = self.data.notes.get(qid, (0, "", ""))[2]
            self.vraag_box.addItem("#%d %s %s" % (qid, L.KIND_NAME[kind], note), (a, b_, qid))
        self.vraag_box.activated.connect(lambda i: self._kies_in_box(self.vraag_box.itemData(i)))
        rij.addWidget(self.vraag_box, 1)
        lay.addLayout(rij)
        # Antwoordvak aanpassen: het gekozen vak staat als blauw vlak in de grafiek. Sleep de randen (of het hele vlak),
        # of typ de tijden. Daarna worden de waarden van die vraag opnieuw berekend en volgen Resultaten en Vergelijken.
        rij2 = QtWidgets.QHBoxLayout()
        self.vak_label = QtWidgets.QLabel("Antwoordvak: kies een vraag.")
        rij2.addWidget(self.vak_label, 1)
        self.sp_a, self.sp_b = QtWidgets.QDoubleSpinBox(), QtWidgets.QDoubleSpinBox()
        for lab, sp in (("Start (s)", self.sp_a), ("Eind (s)", self.sp_b)):
            sp.setDecimals(2)
            sp.setSingleStep(0.1)
            sp.setRange(0.0, max(self.data.t_end(), 1.0))
            sp.setEnabled(False)
            rij2.addWidget(QtWidgets.QLabel(lab))
            rij2.addWidget(sp)
            sp.valueChanged.connect(self._spin_gewijzigd)
        self.btn_herstel = QtWidgets.QPushButton("Herstel origineel vak")
        self.btn_herstel.setEnabled(False)
        self.btn_herstel.clicked.connect(self._herstel_vak)
        rij2.addWidget(self.btn_herstel)
        self.btn_weg = QtWidgets.QPushButton("Vraag verwijderen / terugzetten")
        self.btn_weg.setEnabled(False)
        self.btn_weg.clicked.connect(lambda: self._toggle_weg(self.sel_q))
        rij2.addWidget(self.btn_weg)
        lay.addLayout(rij2)
        self._bouw_geluid(lay)
        self.spin_timer = QtCore.QTimer(self)
        self.spin_timer.setSingleShot(True)
        self.spin_timer.setInterval(500)
        self.spin_timer.timeout.connect(self._spin_klaar)
        self.region = pg.LinearRegionItem(values=(0, 1), movable=True, orientation="vertical",
                                          brush=pg.mkBrush(0, 110, 220, 45))
        for ln in self.region.lines:
            ln.setPen(pg.mkPen(0, 90, 200, width=3))
        self.region.setZValue(30)
        self.region.setVisible(False)
        self.page.chart.pw.addItem(self.region, ignoreBounds=True)
        self.region.sigRegionChanged.connect(self._region_beweegt)
        self.region.sigRegionChangeFinished.connect(self._region_klaar)
        lay.addWidget(self.page, 1)
        self.tabs.addTab(w, "Grafieken")

    def _bouw_stem(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        self.stem_plots = []
        for key, titel, kleur, punten in (("db", "volume (dBFS)", (25, 150, 70), False), ("f0", "toonhoogte (Hz)", (0, 130, 170), True)):
            p = pg.PlotWidget()
            p.setLabel("left", titel)
            p.showGrid(y=True, alpha=0.2)
            t, v = self.data.get(key, self.data.t_start(), self.data.t_end() + 1)
            if len(t):
                if punten:
                    p.plot(t, v, pen=None, symbol="o", symbolSize=4, symbolBrush=pg.mkBrush(*kleur), symbolPen=pg.mkPen(None))
                else:
                    p.plot(t, v, pen=pg.mkPen(*kleur, width=1.2), connect="finite")
            if self.stem_plots:
                p.setXLink(self.stem_plots[0])
            lay.addWidget(p, 1)
            self.stem_plots.append(p)
        self.stem_plots[-1].setLabel("bottom", "tijd (s)")
        info = QtWidgets.QLabel("Scrollen en slepen = verschuiven, scrollwiel = zoomen, rechtsklik = alles tonen. "
                                "Het spectrogram wordt niet opgeslagen, dus staat er alleen live.")
        info.setStyleSheet("color:#666;")
        lay.addWidget(info)
        self.tabs.addTab(w, "Stem")

    def _bouw_resultaten(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        self.res_info = QtWidgets.QLabel()
        self.res_info.setWordWrap(True)
        lay.addWidget(self.res_info)
        self.tbl = _tabel(["Meting", "Controle (ref.)", "Irrelevant", "Gekozen vraag", "Afwijking (z)"], 0)
        lay.addWidget(self.tbl, 3)
        self.qtbl = _tabel(["#", "Soort", "Notitie", "Antwoord (s)", "Afwijking"], 2)
        self.qtbl.cellClicked.connect(self._kies_vraag)
        lay.addWidget(self.qtbl, 2)
        self.tabs.addTab(w, "Resultaten")

    def _bouw_vergelijken(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        rij = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton("Metingen kiezen...")
        b.clicked.connect(self.kies_metingen)
        rij.addWidget(b)
        b = QtWidgets.QPushButton("Exporteer naar Excel...")
        b.clicked.connect(lambda: self.exporteer(False))
        rij.addWidget(b)
        rij.addWidget(QtWidgets.QLabel("Kolommen = vragen (* = antwoordvak aangepast), rijen = metingen; kleur = afwijking t.o.v. de controlevragen."), 1)
        lay.addLayout(rij)
        self.cmp = QtWidgets.QTableWidget(0, 0)
        self.cmp.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        lay.addWidget(self.cmp, 1)
        self.tabs.addTab(w, "Vergelijken")

    def _bouw_vergelijken_orig(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        rij = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton("Metingen kiezen...")
        b.clicked.connect(self.kies_metingen)
        rij.addWidget(b)
        b = QtWidgets.QPushButton("Exporteer naar Excel...")
        b.clicked.connect(lambda: self.exporteer(True))
        rij.addWidget(b)
        rij.addWidget(QtWidgets.QLabel("Zoals tijdens de sessie: zonder aangepaste antwoordvakken en zonder verwijderde vragen."), 1)
        lay.addLayout(rij)
        self.cmp_o = QtWidgets.QTableWidget(0, 0)
        self.cmp_o.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        lay.addWidget(self.cmp_o, 1)
        self.tabs.addTab(w, "Vergelijken oorspronkelijk")

    def _bouw_extern(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        info = QtWidgets.QLabel("Alle ingevoerde externe metingen. Met de knop hieronder voeg je achteraf metingen toe uit een CSV "
                                "(kolommen: tijd of vraag; hartslag; spo2; bloeddruk; ohm, gescheiden door ; zie STAPPENPLAN). "
                                "Bestaande metingen blijven staan.")
        info.setWordWrap(True)
        lay.addWidget(info)
        self.ext_tbl = _tabel(["Tijd", "Soort", "Waarde", "Camera-hartslag", "Status"], 4)
        lay.addWidget(self.ext_tbl, 1)
        rij = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton("Externe metingen toevoegen uit CSV...")
        b.clicked.connect(self.importeer)
        rij.addWidget(b)
        self.ext_msg = QtWidgets.QLabel("")
        self.ext_msg.setWordWrap(True)
        rij.addWidget(self.ext_msg, 1)
        lay.addLayout(rij)
        # Synchronisatie bijstellen: de externe metingen en het externe geluid komen uit dezelfde video, dus ze schuiven samen.
        rij_s = QtWidgets.QHBoxLayout()
        rij_s.addWidget(QtWidgets.QLabel("Synchronisatie: externe metingen en geluid verschuiven met"))
        self.sp_sync = QtWidgets.QDoubleSpinBox()
        self.sp_sync.setRange(-120.0, 120.0)
        self.sp_sync.setDecimals(2)
        self.sp_sync.setSingleStep(0.25)
        self.sp_sync.setSuffix(" s")
        self.sp_sync.setValue(lees_verschuiving(self.folder))
        rij_s.addWidget(self.sp_sync)
        b2 = QtWidgets.QPushButton("Toepassen")
        b2.clicked.connect(self.pas_sync_toe)
        rij_s.addWidget(b2)
        rij_s.addWidget(QtWidgets.QLabel("(+ = later in de grafiek, - = eerder; 0 = zoals bij het invullen)"), 1)
        lay.addLayout(rij_s)
        self.ext_tbl.setRowCount(len(self.data.extern))
        for r, (t, kan, tekst, cam, weg, orig) in enumerate(self.data.extern):
            status = "verwijderd" if weg else ("gewijzigd (was %s)" % orig if orig else "ok")
            for c, text in enumerate([L.fmt_stamp(t), L.EXT_KANALEN[kan][0], tekst, "" if cam is None else "%.0f" % cam, status]):
                item = QtWidgets.QTableWidgetItem(text)
                if weg:
                    item.setForeground(QtGui.QBrush(QtGui.QColor(150, 150, 150)))
                self.ext_tbl.setItem(r, c, item)
        self.tabs.addTab(w, "Extern")

    def _bouw_klassiek(self):
        self.page_kl = ChartPage(self.data, set(L.METING), fixed_keys=L.KLASSIEK_KEYS)
        self.tabs.addTab(self.page_kl, "Klassiek")

    # ---- berekenen en tabellen vullen ----------------------------------------------------------------
    def herbereken(self):
        en = set(self.enabled) & self.avail
        self.dev = rekenen(self.recs, en)
        self.recs_o = self.vakken.recs(origineel=True)
        self.dev_o = rekenen(self.recs_o, en)
        self._vul_resultaten()
        self._vul_vergelijken()
        self._vul_cmp(self.cmp_o, self.dev_o, self.recs_o, markeer=False)
        self._zoom(0)

    def _vul_resultaten(self):
        dev, recs = self.dev, self.recs
        ok = [r for r in recs if r.ok]
        if self.sel_id is None or all(r.id != self.sel_id for r in ok):
            self.sel_id = ok[-1].id if ok else None
        sel = next((r for r in recs if r.id == self.sel_id), None)
        if dev["ready"]:
            tekst = ""
        else:
            tekst = " <b>Te weinig afgeronde vragen:</b> nodig %d controle en %d irrelevant (nu %d en %d)." % (
                dev["need_ctrl"], dev["need_irr"], dev["n_ctrl"], dev["n_irr"])
        self.res_info.setText("<b>Afwijking t.o.v. de controlevragen.</b> Groen = zoals bij controle, rood = sterk afwijkend "
                              "(pijltje = richting). Controle: %d, irrelevant: %d afgeronde vragen. Klik een vraag onderaan om "
                              "haar waarden te zien.%s" % (dev["n_ctrl"], dev["n_irr"], tekst))
        rijen = [m for m in L.METINGEN if m[0] in (set(self.enabled) & self.avail) and m[4] != "none"]
        self.tbl.setRowCount(len(rijen))
        zs = dev["z"].get(self.sel_id, {}) if dev["ready"] else {}
        for r, m in enumerate(rijen):
            k = m[0]
            z = zs.get(k)
            cellen = [m[1], L.fmt(dev["ref"].get(k)), L.fmt(dev["irr"].get(k)),
                      L.fmt(sel.values.get(k)) if sel is not None else "--",
                      "--" if z is None else "%+.1f %s" % (z, "↑" if z > 0 else "↓")]
            for c, text in enumerate(cellen):
                self.tbl.setItem(r, c, _cel(text, z=z if c == 4 else None))
        self.qtbl.setRowCount(len(recs))
        for r, q in enumerate(recs):
            sc = dev["score"].get(q.id) if dev["ready"] else None
            note = q.note + ("" if (q.ok or q.id in self.vakken.weg) else "  (niet afgerond)") + ("  (vak aangepast)" if self.vakken.gewijzigd(q.id) else "") + ("  (VERWIJDERD)" if q.id in self.vakken.weg else "")
            for c, text in enumerate([str(q.id), L.KIND_NAME[q.kind], note, "%.1f" % q.win_s, "--" if sc is None else "%.2f" % sc]):
                self.qtbl.setItem(r, c, _cel(text, z=sc if c == 4 and sc is not None else None,
                                             kleur=L.KIND_COL[q.kind] if c == 1 else None, wit=(c == 1)))

    def _vul_vergelijken(self):
        self._vul_cmp(self.cmp, self.dev, self.recs, markeer=True)

    def _vul_cmp(self, tabel, dev, recs, markeer):
        goed = [r for r in recs if r.ok]
        keys = list(dev["ref"])
        if not dev["ready"] or not goed or not keys:
            tabel.setRowCount(0)
            tabel.setColumnCount(1)
            tabel.setHorizontalHeaderLabels(["Te weinig vragen: nodig >= %d controle en >= %d irrelevant" % (dev["need_ctrl"], dev["need_irr"])])
            return
        tabel.setColumnCount(len(goed) + 1)
        tabel.setRowCount(len(keys) + 1)
        tabel.setHorizontalHeaderLabels(["Controle (ref.)"] + ["#%d %s%s" % (r.id, r.kind, " *" if (markeer and self.vakken.gewijzigd(r.id)) else "") for r in goed])
        tabel.setVerticalHeaderLabels([L.METING[k]["label"] for k in keys] + ["TOTAALSCORE"])
        for r, k in enumerate(keys):
            tabel.setItem(r, 0, QtWidgets.QTableWidgetItem(L.fmt(dev["ref"][k])))
            for c, q in enumerate(goed, start=1):
                z = dev["z"].get(q.id, {}).get(k)
                tabel.setItem(r, c, _cel("--" if z is None else "%+.1f" % z, z=z))
        for c, q in enumerate(goed, start=1):
            sc = dev["score"].get(q.id)
            tabel.setItem(len(keys), c, _cel("--" if sc is None else "%.2f" % sc, z=sc))

    def exporteer(self, oorspronkelijk):
        naam = os.path.basename(os.path.normpath(self.folder))
        standaard = os.path.join(self.folder, "vergelijking_oorspronkelijk.xlsx" if oorspronkelijk else "vergelijking.xlsx")
        pad, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Exporteer naar Excel", standaard, "Excel (*.xlsx)")
        if not pad:
            return
        if not pad.lower().endswith(".xlsx"):
            pad += ".xlsx"
        dev, recs = (self.dev_o, self.recs_o) if oorspronkelijk else (self.dev, self.recs)
        titel = "%s - vergelijking%s" % (naam, " (oorspronkelijk)" if oorspronkelijk else "")
        try:
            exporteer_xlsx(pad, dev, recs, self.vakken, titel, oorspronkelijk)
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "Exporteren mislukt", str(e))
            return
        QtWidgets.QMessageBox.information(self, "Klaar", "Opgeslagen als:\n" + pad)

    # ---- acties -------------------------------------------------------------------------------------
    def _kies_vraag(self, row, col):
        self.sel_id = self.recs[row].id
        self._vul_resultaten()
        self._kies_q(self.sel_id)
        if self.sel_id in self.vakken.vak:
            self._selecteer_vak(self.sel_id)

    # ---- antwoordvakken aanpassen -----------------------------------------------------------------------
    def _vakken_naar_grafiek(self):
        """De antwoordvlakken in de grafiek volgen de (aangepaste) vakken."""
        vl = []
        for a, b, qid in self.spans_orig:
            if self.vakken.gewijzigd(qid):
                a, b = self.vakken.vak[qid]
            vl.append((a, b, qid))
        self.data.a_spans = vl

    def _kies_in_box(self, waarde):
        if not waarde:
            return
        a, b, qid = waarde
        self.page.jump_span(a, b)
        self._kies_q(qid)
        if qid in self.vakken.vak:
            self._selecteer_vak(qid)
        else:
            self.vak_id = None
            self.region.setVisible(False)
            self.sp_a.setEnabled(False)
            self.sp_b.setEnabled(False)
            self.btn_herstel.setEnabled(False)
            self.vak_label.setText("Vraag #%d had geen antwoord, dus geen antwoordvak." % qid)

    def _bouw_geluid(self, lay):
        """Staat audio_extern.wav in de map (zie leugendetector_geluid_toevoegen.py), dan kun je het geluid afspelen terwijl een
        rode lijn in de grafiek meeloopt en de grafiek meescrolt."""
        self.speler = None
        pad = os.path.join(self.folder, "audio_extern.wav")
        if QMediaPlayer is None or not os.path.exists(pad):
            return
        self.speler = QMediaPlayer()
        self.speler_uit = QAudioOutput()
        self.speler.setAudioOutput(self.speler_uit)
        self.speler.setSource(QtCore.QUrl.fromLocalFile(os.path.abspath(pad)))
        rij = QtWidgets.QHBoxLayout()
        self.btn_geluid = QtWidgets.QPushButton("Geluid afspelen vanaf het midden van de grafiek")
        self.btn_geluid.clicked.connect(self._geluid_toggle)
        rij.addWidget(self.btn_geluid)
        lay.addLayout(rij)
        self.cursor = pg.InfiniteLine(angle=90, pen=pg.mkPen(220, 30, 30, width=2))
        self.cursor.setZValue(40)
        self.cursor.setVisible(False)
        self.page.chart.pw.addItem(self.cursor, ignoreBounds=True)
        self.geluid_timer = QtCore.QTimer(self)
        self.geluid_timer.setInterval(100)
        self.geluid_timer.timeout.connect(self._geluid_tik)

    def _geluid_speelt(self):
        return self.speler is not None and self.speler.playbackState() == QMediaPlayer.PlaybackState.PlayingState

    def _geluid_toggle(self):
        if self._geluid_speelt():
            self.speler.pause()
            self.geluid_timer.stop()
            self.btn_geluid.setText("Geluid afspelen vanaf het midden van de grafiek")
            return
        x0, x1 = self.page.chart.vb.viewRange()[0]
        self.speler.setPosition(int(max((x0 + x1) / 2.0, 0.0) * 1000))
        self.speler.play()
        self.cursor.setVisible(True)
        self.geluid_timer.start()
        self.btn_geluid.setText("Pauze")

    def _geluid_tik(self):
        t = self.speler.position() / 1000.0
        self.cursor.setPos(t)
        x0, x1 = self.page.chart.vb.viewRange()[0]
        w = x1 - x0
        if t > x0 + 0.8 * w or t < x0:                 # de grafiek loopt mee met het geluid
            self.page.chart.set_x(t - 0.2 * w, t + 0.8 * w, user=True)
        if not self._geluid_speelt():
            self.geluid_timer.stop()
            self.btn_geluid.setText("Geluid afspelen vanaf het midden van de grafiek")

    def _kies_q(self, qid):
        self.sel_q = qid
        self.btn_weg.setEnabled(True)
        self.btn_weg.setText("Vraag #%d %s" % (qid, "terugzetten" if qid in self.vakken.weg else "verwijderen"))

    def _toggle_weg(self, qid):
        if qid is None:
            return
        self.vakken.zet_weg(qid, qid not in self.vakken.weg)
        self._kies_q(qid)
        self._na_vakwijziging()

    def _zet_vak_widgets(self):
        a, b = self.vakken.vak[self.vak_id]
        for w in (self.region, self.sp_a, self.sp_b):
            w.blockSignals(True)
        self.region.setRegion((a, b))
        self.sp_a.setValue(a)
        self.sp_b.setValue(b)
        for w in (self.region, self.sp_a, self.sp_b):
            w.blockSignals(False)
        self.region.setVisible(True)
        self.sp_a.setEnabled(True)
        self.sp_b.setEnabled(True)
        self.btn_herstel.setEnabled(self.vakken.gewijzigd(self.vak_id))
        self.vak_label.setText("Antwoordvak van vraag #%d: %s tot %s (%.1f s). Sleep de blauwe randen of het vlak, of typ de tijden.%s" % (
            self.vak_id, L.fmt_stamp(a), L.fmt_stamp(b), b - a, "  [aangepast]" if self.vakken.gewijzigd(self.vak_id) else ""))

    def _selecteer_vak(self, qid):
        self.vak_id = qid
        self._zet_vak_widgets()

    def _region_beweegt(self):
        a, b = self.region.getRegion()
        for sp, v in ((self.sp_a, a), (self.sp_b, b)):
            sp.blockSignals(True)
            sp.setValue(v)
            sp.blockSignals(False)

    def _region_klaar(self):
        if self.vak_id is not None:
            a, b = self.region.getRegion()
            self._pas_vak_toe(a, b)

    def _spin_gewijzigd(self, _=None):
        self.spin_timer.start()

    def _spin_klaar(self):
        if self.vak_id is not None:
            self._pas_vak_toe(self.sp_a.value(), self.sp_b.value())

    def _herstel_vak(self):
        if self.vak_id is not None:
            self.vakken.terugzetten(self.vak_id)
            self._na_vakwijziging()

    def _pas_vak_toe(self, a, b):
        try:
            self.vakken.zet_vak(self.vak_id, a, b)
        except ValueError as e:
            self.vak_label.setText(str(e))
            return
        self._na_vakwijziging()

    def _na_vakwijziging(self):
        """Opslaan, opnieuw rekenen en alle tabbladen bijwerken."""
        self.vakken.opslaan()
        self.recs = self.vakken.recs()
        self._vakken_naar_grafiek()
        if self.vak_id is not None:
            self._zet_vak_widgets()
        self.page.chart.refresh()
        self.page_kl.chart.refresh()
        self.herbereken()

    def _spring_naar(self, t):
        self.tabs.setCurrentIndex(1)
        self.page.jump_time(t)

    def kies_metingen(self):
        dlg = L.SettingsDialog(self, set(self.enabled))
        if dlg.exec():
            self.enabled = set(dlg.result_set())
            self.page.chart.set_enabled(set(self.enabled))
            self.page.chart.refresh()
            self.herbereken()

    def importeer(self):
        pad, _ = QtWidgets.QFileDialog.getOpenFileName(self, "CSV met externe metingen", os.path.expanduser("~"), "CSV (*.csv);;Alles (*)")
        if not pad:
            return
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                L.importeer_extern(self.folder, pad)
        except SystemExit as e:
            buf.write(str(e))
        except Exception as e:
            buf.write("Fout: %s" % e)
        melding = buf.getvalue().strip()
        self.laden()
        self.tabs.setCurrentIndex(5)
        self.ext_msg.setText(melding[-600:])

    def pas_sync_toe(self):
        off = self.sp_sync.value()
        try:
            n_ok, n_weg, geluid = verschuif_extern(self.folder, off)
        except Exception as e:
            self.ext_msg.setText("Fout bij verschuiven: %s" % e)
            return
        if self.speler is not None and self._geluid_speelt():
            self._geluid_toggle()
        self.laden()
        self.tabs.setCurrentIndex(5)
        self.ext_msg.setText("Verschoven met %+.2f s: %d metingen%s%s." % (
            off, n_ok, ", %d vielen voor het begin van de sessie en zijn (voorlopig) weggelaten" % n_weg if n_weg else "",
            " en het geluid" if geluid else ""))

    def _zoom(self, d):
        """Tekst in de tabellen groter (d=1) of kleiner (d=-1); d=0 past alleen de huidige maat toe."""
        self.font_pt = max(-4, min(14, self.font_pt + d))
        f = QtGui.QFont()
        pt = (f.pointSize() if f.pointSize() > 0 else 12) + self.font_pt
        f.setPointSize(max(pt, 6))
        for t in (self.tbl, self.qtbl, self.cmp, self.cmp_o, self.ext_tbl):
            t.setFont(f)
            t.resizeRowsToContents()
        for t in (self.cmp, self.cmp_o):
            if t.columnCount() > 1:
                t.resizeColumnsToContents()


def main():
    ap = argparse.ArgumentParser(description="Leugendetector 3000: een sessie terugkijken (alle tabbladen)")
    ap.add_argument("map", help="sessiemap (ruw, of bijgesneden met leugendetector_bewerken.py)")
    ap.add_argument("--tekst", action="store_true", help="geen venster: toon de vergelijkingstabel in de terminal")
    args = ap.parse_args()
    folder = args.map.rstrip("/")
    if not os.path.isdir(folder) or not os.path.exists(os.path.join(folder, "vragen.csv")):
        sys.exit("Geen sessiemap (vragen.csv ontbreekt): %s" % folder)
    if args.tekst:
        print(tekst_overzicht(folder))
        return
    if not (os.path.exists(os.path.join(folder, "video.csv")) or os.path.exists(os.path.join(folder, "audio.csv"))):
        sys.exit("Geen video.csv of audio.csv in " + folder)
    if L._QT_ERROR is not None:
        sys.exit("PyQt6/pyqtgraph ontbreekt (%s).\nInstalleer:  pip install PyQt6 pyqtgraph" % L._QT_ERROR)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    app.setStyle("Fusion")
    L._apply_light_theme(app)
    win = TerugkijkVenster(folder)
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
