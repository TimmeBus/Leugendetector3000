#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Leugendetector 3000 - EXTERNE METINGEN INVULLEN BIJ EEN VIDEO
=============================================================
Je hebt een video van de externe apparaten (vingerklem, bloeddrukmeter, multimeter) tijdens het interview.
Dit programma speelt die video af en laat je de waarden intypen terwijl je kijkt. Elke invoer krijgt de tijd van de
video op dat moment, omgerekend naar de tijd van de sessie. Zo ontstaat een CSV die je met
leugendetector_bewerken.py (--extern) of in leugendetector_terugkijken.py (tabblad Extern) toevoegt.

Synchroniseren: spoel de video naar het moment dat de eerste vraag begint (hetzelfde moment als de eerste vraag in
de sessie) en klik "Synchroniseer". Vanaf dan loopt de tijd mee met de video, ook als je pauzeert, terugspoelt of
de snelheid verandert.

Gebruik (leugendetector3000.py moet in dezelfde map staan):
  python leugendetector_extern_maken.py extern_video.mp4 --map logs/ExperimentMarijn
  python leugendetector_extern_maken.py extern_video.mp4 --map logs/ExperimentMarijn --uit metingen.csv
  python leugendetector_extern_maken.py extern_video.mp4 --sync-tijd 00:03        # zonder sessiemap

--map  de sessiemap (ruw of bijgesneden): de tijd van de eerste vraag wordt daaruit gelezen.
--uit  het CSV-bestand dat gemaakt wordt (standaard <videonaam>_metingen.csv). Bestaat het al, dan ga je daarmee verder.

Bediening in het venster:
  Enter in een veld of "Log"   alle ingevulde velden opslaan met de huidige videotijd
  Ctrl/Cmd + 1..4              naar veld hartslag, SpO2, bloeddruk, huidweerstand
  Esc                          afspelen / pauzeren
  Ctrl/Cmd + links/rechts      5 seconden terug / vooruit (met Shift: 1 seconde)
  dubbelklik op een rij        video springt naar dat moment
"""
import argparse
import csv
import json
import os
import sys

try:
    import leugendetector3000 as L
except ImportError:
    sys.exit("leugendetector3000.py moet in dezelfde map staan als dit bestand.")

KOP = ["tijd", "hartslag", "spo2", "bloeddruk", "ohm"]
VELDEN = [("hartslag", "hr", "Hartslag", "bpm"), ("spo2", "spo2", "SpO2", "%"),
          ("bloeddruk", "bp", "Bloeddruk", "124/81"), ("ohm", "ohm", "Huidweerstand", "MOhm, max 20")]


# ----------------------------------------------------------------------
# Rekenwerk (zonder venster, testbaar)
# ----------------------------------------------------------------------
def fmt_tijd(t):
    """Seconden -> 'mm:ss,cc' (centiseconden afgerond zonder dat de seconden 60 worden)."""
    cs = max(0, int(round(t * 100)))
    m, rest = divmod(cs, 6000)
    return "%02d:%02d,%02d" % (m, rest // 100, rest % 100)


def eerste_vraag_tijd(map_):
    """Tijd (sessieklok) waarop de eerste vraag begint, uit markers.csv van een ruwe of bijgesneden sessiemap."""
    with open(os.path.join(map_, "markers.csv"), newline="") as fh:
        for r in csv.DictReader(fh):
            if r.get("type") == "vraag_start":
                return float(r["t"])
    raise ValueError("geen vraag gevonden in %s/markers.csv" % map_)


def valideer(waarden):
    """waarden = {kolom: tekst}. -> (schone dict, foutmelding of None). Dezelfde controle als bij het invullen tijdens de sessie."""
    schoon = {}
    for kol, kanaal, naam, _ in VELDEN:
        tekst = (waarden.get(kol) or "").strip()
        if not tekst:
            continue
        try:
            L.parse_ext(kanaal, tekst)
        except ValueError as e:
            return None, "%s: %s" % (naam, e)
        schoon[kol] = tekst
    if not schoon:
        return None, "Vul minstens één waarde in."
    return schoon, None


def schrijf(pad, rijen):
    """rijen = [(sessietijd_s, {kolom: tekst})]; gesorteerd op tijd. Schrijft eerst een tijdelijk bestand."""
    rijen = sorted(rijen, key=lambda r: r[0])
    with open(pad + ".tmp", "w", newline="") as fh:
        w = csv.writer(fh, delimiter=";")
        w.writerow(KOP)
        for t, d in rijen:
            w.writerow([fmt_tijd(t)] + [d.get(k, "") for k in KOP[1:]])
    os.replace(pad + ".tmp", pad)


def lees(pad):
    rijen = []
    if os.path.exists(pad):
        with open(pad, newline="", encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh, delimiter=";"):
                try:
                    t = L._tijd_naar_s(r["tijd"], {})
                except (ValueError, KeyError):
                    continue
                rijen.append((t, {k: (r.get(k) or "") for k in KOP[1:]}))
    return rijen


# ----------------------------------------------------------------------
# Venster
# ----------------------------------------------------------------------
QtCore, QtGui, QtWidgets = L.QtCore, L.QtGui, L.QtWidgets

try:
    from PyQt6.QtMultimedia import QMediaPlayer, QAudioOutput
    from PyQt6.QtMultimediaWidgets import QVideoWidget
    _MM_ERROR = None
except Exception as _e:
    QMediaPlayer = QAudioOutput = QVideoWidget = None
    _MM_ERROR = _e


class InvulVenster(QtWidgets.QMainWindow):
    def __init__(self, video, uit, t_eerste):
        super().__init__()
        self.uit, self.sync_pad = uit, uit + ".sync.json"
        self.t_eerste = t_eerste                       # sessietijd van de eerste vraag
        self.anker = None                              # videotijd (s) van het synchronisatiemoment
        self.rijen = lees(uit)                         # [(sessietijd, {kolom: tekst})]
        self.setWindowTitle("Externe metingen invullen: " + os.path.basename(video))
        self.resize(1300, 800)
        self.player = QMediaPlayer()
        self.audio = QAudioOutput()
        self.player.setAudioOutput(self.audio)
        self.vw = QVideoWidget()
        self.player.setVideoOutput(self.vw)
        self.player.setSource(QtCore.QUrl.fromLocalFile(os.path.abspath(video)))
        if os.path.exists(self.sync_pad):
            try:
                with open(self.sync_pad) as fh:
                    self.anker = float(json.load(fh)["anker_video_s"])
            except (OSError, ValueError, KeyError):
                pass
        self._bouw()
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._tik)
        self.timer.start(100)
        self._vul_tabel()
        self._status("Spoel naar het moment dat de eerste vraag begint en klik 'Synchroniseer'." if self.anker is None
                     else "Eerdere synchronisatie geladen. Controleer die door naar de eerste vraag te gaan.")

    def _bouw(self):
        c = QtWidgets.QWidget()
        self.setCentralWidget(c)
        hl = QtWidgets.QHBoxLayout(c)
        links = QtWidgets.QVBoxLayout()
        links.addWidget(self.vw, 1)
        rij = QtWidgets.QHBoxLayout()
        self.btn_play = QtWidgets.QPushButton("Afspelen / pauze (Esc)")
        self.btn_play.clicked.connect(self.toggle)
        rij.addWidget(self.btn_play)
        for tekst, d in (("-5 s", -5), ("+5 s", 5)):
            b = QtWidgets.QPushButton(tekst)
            b.clicked.connect(lambda _=False, d=d: self.sprong(d))
            rij.addWidget(b)
        self.snelheid = QtWidgets.QComboBox()
        for s in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
            self.snelheid.addItem("%gx" % s, s)
        self.snelheid.setCurrentIndex(2)
        self.snelheid.activated.connect(lambda i: self.player.setPlaybackRate(self.snelheid.itemData(i)))
        rij.addWidget(self.snelheid)
        links.addLayout(rij)
        self.slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.slider.setRange(0, 1000)
        self.slider.sliderMoved.connect(self._slider)
        links.addWidget(self.slider)
        self.klok = QtWidgets.QLabel()
        self.klok.setStyleSheet("font-size:18px;font-weight:bold;")
        links.addWidget(self.klok)
        hl.addLayout(links, 3)

        rechts = QtWidgets.QVBoxLayout()
        self.btn_sync = QtWidgets.QPushButton("Synchroniseer: hier begint de eerste vraag (%s)" % fmt_tijd(self.t_eerste))
        self.btn_sync.clicked.connect(self.synchroniseer)
        rechts.addWidget(self.btn_sync)
        grid = QtWidgets.QGridLayout()
        self.velden = {}
        for i, (kol, _, naam, ph) in enumerate(VELDEN):
            lab = QtWidgets.QLabel("%d  %s" % (i + 1, naam))
            e = QtWidgets.QLineEdit()
            e.setPlaceholderText(ph)
            e.returnPressed.connect(self.log)
            grid.addWidget(lab, 0, i)
            grid.addWidget(e, 1, i)
            self.velden[kol] = e
            sc = QtGui.QShortcut(QtGui.QKeySequence("Ctrl+%d" % (i + 1)), self)
            sc.activated.connect(lambda e=e: (e.setFocus(), e.selectAll()))
        ordr = [self.velden[k] for k, _, _, _ in VELDEN]
        for a, b in zip(ordr, ordr[1:]):
            QtWidgets.QWidget.setTabOrder(a, b)
        rechts.addLayout(grid)
        rij2 = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton("Log (Enter)")
        b.clicked.connect(self.log)
        rij2.addWidget(b)
        b = QtWidgets.QPushButton("Geselecteerde rij verwijderen")
        b.clicked.connect(self.verwijder)
        rij2.addWidget(b)
        rechts.addLayout(rij2)
        self.melding = QtWidgets.QLabel("")
        self.melding.setWordWrap(True)
        rechts.addWidget(self.melding)
        self.tabel = QtWidgets.QTableWidget(0, 5)
        self.tabel.setHorizontalHeaderLabels(["Tijd (sessie)", "Hartslag", "SpO2", "Bloeddruk", "Ohm"])
        self.tabel.verticalHeader().setVisible(False)
        self.tabel.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tabel.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.tabel.cellDoubleClicked.connect(self._naar_rij)
        rechts.addWidget(self.tabel, 1)
        self.uitlabel = QtWidgets.QLabel("Opgeslagen in: %s" % self.uit)
        self.uitlabel.setWordWrap(True)
        self.uitlabel.setStyleSheet("color:#666;")
        rechts.addWidget(self.uitlabel)
        hl.addLayout(rechts, 2)
        for tekens, fn in (("Esc", self.toggle), ("Ctrl+Left", lambda: self.sprong(-5)), ("Ctrl+Right", lambda: self.sprong(5)),
                           ("Ctrl+Shift+Left", lambda: self.sprong(-1)), ("Ctrl+Shift+Right", lambda: self.sprong(1))):
            sc = QtGui.QShortcut(QtGui.QKeySequence(tekens), self)
            sc.activated.connect(fn)

    # ---- tijd -----------------------------------------------------------------------------------
    def video_s(self):
        return self.player.position() / 1000.0

    def sessie_tijd(self, video_s=None):
        """Videotijd -> sessietijd; None zolang er niet gesynchroniseerd is."""
        if self.anker is None:
            return None
        v = self.video_s() if video_s is None else video_s
        return self.t_eerste + (v - self.anker)

    def _tik(self):
        dur = max(self.player.duration(), 1)
        if not self.slider.isSliderDown():
            self.slider.setValue(int(1000 * self.player.position() / dur))
        t = self.sessie_tijd()
        self.klok.setText("Video %s    Sessie %s" % (fmt_tijd(self.video_s()), "niet gesynchroniseerd" if t is None else fmt_tijd(t)))

    def _slider(self, v):
        self.player.setPosition(int(self.player.duration() * v / 1000.0))

    def sprong(self, d):
        self.player.setPosition(max(0, int(self.player.position() + d * 1000)))

    def toggle(self):
        if self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.player.pause()
        else:
            self.player.play()

    def _status(self, tekst):
        self.melding.setText(tekst)

    # ---- acties -----------------------------------------------------------------------------------
    def synchroniseer(self):
        self.anker = self.video_s()
        with open(self.sync_pad, "w") as fh:
            json.dump({"anker_video_s": self.anker, "t_eerste_vraag_s": self.t_eerste}, fh)
        self._status("Gesynchroniseerd: video %s = sessie %s. Nu kun je invullen; de tijd loopt mee met de video." % (
            fmt_tijd(self.anker), fmt_tijd(self.t_eerste)))

    def log(self):
        t = self.sessie_tijd()
        if t is None:
            self._status("Eerst synchroniseren: spoel naar het begin van de eerste vraag en klik op 'Synchroniseer'.")
            return
        if t < 0:
            self._status("Dit moment ligt vóór het begin van de sessie; niet opgeslagen.")
            return
        schoon, fout = valideer({k: e.text() for k, e in self.velden.items()})
        if fout:
            self._status(fout + " (niets opgeslagen)")
            return
        self.rijen.append((t, schoon))
        schrijf(self.uit, self.rijen)
        for e in self.velden.values():
            e.clear()
        self.velden["hartslag"].setFocus()
        self._vul_tabel()
        self._status("Opgeslagen op sessie %s: %s" % (fmt_tijd(t), ", ".join("%s %s" % (k, v) for k, v in schoon.items())))

    def verwijder(self):
        r = self.tabel.currentRow()
        if 0 <= r < len(self.rijen):
            self.rijen.sort(key=lambda x: x[0])
            del self.rijen[r]
            schrijf(self.uit, self.rijen)
            self._vul_tabel()

    def _naar_rij(self, r, c):
        if self.anker is not None and 0 <= r < len(self.rijen):
            self.player.setPosition(int(1000 * (self.anker + self.rijen[r][0] - self.t_eerste)))

    def _vul_tabel(self):
        self.rijen.sort(key=lambda x: x[0])
        self.tabel.setRowCount(len(self.rijen))
        for r, (t, d) in enumerate(self.rijen):
            for c, tekst in enumerate([fmt_tijd(t)] + [d.get(k, "") for k in KOP[1:]]):
                self.tabel.setItem(r, c, QtWidgets.QTableWidgetItem(tekst))
        self.tabel.scrollToBottom()


def main():
    ap = argparse.ArgumentParser(description="Leugendetector 3000: externe metingen invullen bij een video")
    ap.add_argument("video", help="video van de externe apparaten (mp4, mov, ...)")
    ap.add_argument("--map", help="sessiemap (ruw of bijgesneden): hieruit komt de tijd van de eerste vraag")
    ap.add_argument("--sync-tijd", help="tijd van de eerste vraag (mm:ss), als je geen --map opgeeft")
    ap.add_argument("--uit", help="CSV die gemaakt wordt (standaard <video>_metingen.csv)")
    args = ap.parse_args()
    if not os.path.isfile(args.video):
        sys.exit("Video niet gevonden: " + args.video)
    try:
        if args.map:
            t_eerste = eerste_vraag_tijd(args.map.rstrip("/"))
        elif args.sync_tijd:
            t_eerste = L._tijd_naar_s(args.sync_tijd, {})
        else:
            sys.exit("Geef --map logs/<sessie> op (voor de tijd van de eerste vraag), of --sync-tijd mm:ss.")
    except (ValueError, OSError) as e:
        sys.exit(str(e))
    uit = args.uit or os.path.splitext(args.video)[0] + "_metingen.csv"
    if L._QT_ERROR is not None:
        sys.exit("PyQt6/pyqtgraph ontbreekt (%s).\nInstalleer:  pip install PyQt6 pyqtgraph" % L._QT_ERROR)
    if _MM_ERROR is not None:
        sys.exit("PyQt6 mist het videodeel (%s).\nInstalleer:  pip install --upgrade PyQt6" % _MM_ERROR)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    app.setStyle("Fusion")
    L._apply_light_theme(app)
    win = InvulVenster(args.video, uit, t_eerste)
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
