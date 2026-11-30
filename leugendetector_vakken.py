# -*- coding: utf-8 -*-
"""
Antwoordvakken aanpassen (hulpmodule voor leugendetector_terugkijken.py)
=======================================================================
Een antwoordvak is het stuk tijd waarin de metingen van een vraag worden gemiddeld: van het moment dat de
testpersoon aan de beurt is tot het moment dat de afnemer de beurt terugneemt (maximaal ANSWER_MAX_S seconden).
Staat dat vak een beetje scheef (te laat op Spatie gedrukt, de volgende vraag valt er net in, of het eind van het
antwoord mist), dan kun je het hier verschuiven. De waarden van die vraag worden opnieuw berekend uit video.csv en
audio.csv, met dezelfde regels als tijdens de sessie, en alles wat daarvan afhangt (Resultaten, Vergelijken) volgt.

Wat er op schijf gebeurt (het opnameprogramma en zijn bestanden blijven zoals ze zijn):
  antwoordvakken.csv     nieuw: alleen de vragen waarvan je het vak hebt aangepast (id, start, eind)
  verwijderde_vragen.csv nieuw: vragen die je hebt verwijderd (ze blijven in vragen.csv staan, met ok=0, zodat de nummering klopt)
  vragen_origineel.csv   nieuw: kopie van vragen.csv zoals die was, één keer gemaakt vóór de eerste aanpassing
  vragen.csv             bijgewerkt: nieuwe waarden voor aangepaste vragen (zodat --analyse ook klopt)
  analyse.csv, samenvatting.txt   opnieuw berekend
Een vak terugzetten haalt de vraag weer uit antwoordvakken.csv en herstelt de oorspronkelijke waarden.
"""
import contextlib
import csv
import io
import os
import shutil

import numpy as np

import leugendetector3000 as L

MIN_VAK_S = 0.5            # kortste vak dat je kunt instellen


def _lees_dicts(pad):
    with open(pad, newline="") as fh:
        rd = csv.DictReader(fh)
        return list(rd.fieldnames), list(rd)


class Antwoordvakken:
    def __init__(self, folder, data):
        """data = FileData van dezelfde map (heeft de kolommen van video.csv en audio.csv al ingelezen)."""
        self.folder, self.data = folder, data
        orig = os.path.join(folder, "vragen_origineel.csv")
        self.kop, self.rijen = _lees_dicts(orig if os.path.exists(orig) else os.path.join(folder, "vragen.csv"))
        self.rij = {int(r["id"]): r for r in self.rijen}
        self.basis = {}                       # id -> (start, eind) zoals tijdens de sessie
        for qid, r in self.rij.items():
            if r.get("t_beurt") not in (None, ""):
                a = float(r["t_beurt"])
                self.basis[qid] = (a, a + float(r["venster_s"]))
        self.vak = dict(self.basis)           # id -> huidig (start, eind)
        self.weg = set()                      # ids van vragen die je hebt verwijderd (tellen niet mee)
        wpad = os.path.join(folder, "verwijderde_vragen.csv")
        if os.path.exists(wpad):
            _, rows = _lees_dicts(wpad)
            for r in rows:
                try:
                    if int(r["id"]) in self.rij:
                        self.weg.add(int(r["id"]))
                except (ValueError, KeyError):
                    pass
        pad = os.path.join(folder, "antwoordvakken.csv")
        if os.path.exists(pad):
            _, rows = _lees_dicts(pad)
            for r in rows:
                try:
                    qid, a, b = int(r["id"]), float(r["start"]), float(r["eind"])
                except (ValueError, KeyError):
                    continue
                if qid in self.basis:
                    self.vak[qid] = (a, b)
        self.vt = data.data["ear"][0] if "ear" in data.data else np.array([])   # tijden van de beeldframes
        self._ijk()
        self.entries = self._lees_extern()

    # ---- hulp ------------------------------------------------------------------------------------------
    def _lees_extern(self):
        out = []
        pad = os.path.join(self.folder, "extern.csv")
        if os.path.exists(pad):
            with open(pad, newline="") as fh:
                for r in csv.DictReader(fh):
                    try:
                        e = L.ExtEntry(int(r["id"]), float(r["t"]), r["kanaal"], float(r["waarde1"]),
                                       float(r["waarde2"]) if r.get("waarde2") else None, None)
                    except (ValueError, KeyError):
                        continue
                    e.deleted = r.get("status") == "verwijderd"
                    out.append(e)
        return out

    def _ijk(self):
        """Tijdstempels van frames en geluidsblokken lopen iets voor op het moment waarop ze als 'in het venster' werden
        gemerkt (verwerkingsvertraging). Dat verschil (per bron) halen we uit de sessie zelf, zodat een opnieuw berekend
        oorspronkelijk vak dezelfde rijen kiest als tijdens de sessie."""
        self.delta = {"video": (0.0, 0.0), "audio": (0.0, 0.0)}      # (begin, eind) per bron
        for naam, bron in (("video.csv", "video"), ("audio.csv", "audio")):
            pad = os.path.join(self.folder, naam)
            if not os.path.exists(pad):
                continue
            eerste, laatste = {}, {}
            with open(pad, newline="") as fh:
                rd = csv.DictReader(fh)
                for r in rd:
                    if r["in_window"] == "1" and r["q_id"]:
                        q = int(r["q_id"])
                        t = float(r["t"])
                        eerste.setdefault(q, t)
                        laatste[q] = t
            d0 = [self.basis[q][0] - t for q, t in eerste.items() if q in self.basis]
            d1 = [self.basis[q][1] - t for q, t in laatste.items() if q in self.basis]
            if d0 and d1:
                self.delta[bron] = (float(np.median(d0)), float(np.median(d1)))

    def gewijzigd(self, qid):
        return qid in self.basis and self.vak[qid] != self.basis[qid]

    def ids_met_vak(self):
        return sorted(self.basis)

    # ---- opnieuw rekenen ----------------------------------------------------------------------------------
    def _waarden(self, qid):
        """Waarden van een vraag voor het huidige vak. Onaangepast: precies die uit de sessie."""
        r = self.rij[qid]
        orig = {k: (float(r[k]) if r.get(k) not in (None, "") else None) for k in L.METING if k in r}
        if not self.gewijzigd(qid):
            return orig
        a, b = self.vak[qid]
        win = b - a
        out = dict(orig)
        for k, m in L.METING.items():
            agg = m["agg"]
            if agg == "ext" or agg == "none":
                continue
            if k == "pupil" and orig.get(k) is None:
                continue                       # pupil telt alleen bij voldoende kwaliteit; die kwaliteitsregel is hier niet bekend
            if agg in ("mean", "std", "frac"):
                if k not in self.data.data:
                    continue
                t, v = self.data.data[k]
                d0, d1 = self.delta["audio" if m["bron"] == "audio" else "video"]
                sel = (t + d0 >= a) & (t + d1 <= b) & np.isfinite(v)
                x = v[sel]
                out[k] = None if len(x) < L.MIN_SAMPLES else float(np.std(x) if agg == "std" else np.mean(x))
            elif agg == "rate":
                if k not in self.data.data:
                    continue
                t, v = self.data.data[k]
                d0, d1 = self.delta["video"]
                sel = (t + d0 >= a) & (t + d1 <= b)
                nvid = int(np.count_nonzero((self.vt + d0 >= a) & (self.vt + d1 <= b)))
                geldig = sel & np.isfinite(v)
                n = int(np.count_nonzero(geldig))
                ok = win >= L.MIN_ANSWER_S and nvid > 0 and n >= 0.5 * nvid
                out[k] = float(np.sum(v[geldig])) * 60.0 / win if ok else None
            # 'single' (reactietijd, lengte reactie) hangt aan het eerste woord en blijft wat het was.
        return out

    def _ext_per_vraag(self, origineel=False):
        vr = []
        vakken = self.basis if origineel else self.vak
        for qid, r in self.rij.items():
            ts = float(r["t_start"])
            if qid in vakken:
                a, b = vakken[qid]
                vr.append((qid, ts, a, b - a))
            else:
                vr.append((qid, ts, None, 0.0))       # geen antwoord: de koppeling loopt dan vanaf de vraagstart
        return L.ext_koppel(vr, self.entries)

    def recs(self, origineel=False):
        """Alle vragen als Rec. origineel=True: zoals tijdens de sessie, dus zonder aangepaste antwoordvakken en zonder
        verwijderde vragen (de externe metingen worden wel aan de oorspronkelijke vakken gekoppeld)."""
        if origineel:
            ex = self._ext_per_vraag(origineel=True)
            out = []
            for qid, r in self.rij.items():
                vals = {k: (float(r[k]) if r.get(k) not in (None, "") else None) for k in L.METING if k in r}
                vals.update(ex.get(qid, {}))
                out.append(L.Rec(qid, r["soort"], r["notitie"], r["ok"] == "1", vals, float(r["venster_s"])))
            return out
        ex = self._ext_per_vraag()
        out = []
        for qid, r in self.rij.items():
            vals = self._waarden(qid)
            vals.update(ex.get(qid, {}))
            if self.gewijzigd(qid):
                a, b = self.vak[qid]
                win = b - a
                ok = win >= L.MIN_ANSWER_S and r.get("genegeerd") != "1"
            else:
                win = float(r["venster_s"])
                ok = r["ok"] == "1"
            if qid in self.weg:
                ok = False
            out.append(L.Rec(qid, r["soort"], r["notitie"], ok, vals, win))
        return out

    # ---- aanpassen ------------------------------------------------------------------------------------------
    def zet_vak(self, qid, a, b):
        """Nieuw vak instellen (begrensd op MIN_VAK_S en ANSWER_MAX_S). -> (a, b) zoals opgeslagen."""
        if qid not in self.basis:
            raise ValueError("vraag %d heeft geen antwoordvak (er was geen antwoord)" % qid)
        a, b = float(a), float(b)
        if b - a < MIN_VAK_S:
            b = a + MIN_VAK_S
        if b - a > L.ANSWER_MAX_S:
            b = a + L.ANSWER_MAX_S
        self.vak[qid] = (round(a, 3), round(b, 3))
        return self.vak[qid]

    def zet_weg(self, qid, weg):
        """Vraag verwijderen (weg=True) of terugzetten. De vraag blijft in vragen.csv staan (zodat C1, C2, R1... hun
        nummers houden), maar telt niet meer mee."""
        if qid not in self.rij:
            raise ValueError("onbekende vraag %d" % qid)
        (self.weg.add if weg else self.weg.discard)(qid)

    def terugzetten(self, qid):
        if qid in self.basis:
            self.vak[qid] = self.basis[qid]

    # ---- opslaan --------------------------------------------------------------------------------------------
    def opslaan(self):
        """Schrijft antwoordvakken.csv, werkt vragen.csv bij (met kopie vragen_origineel.csv) en rekent analyse opnieuw."""
        f = self.folder
        pad = os.path.join(f, "antwoordvakken.csv")
        aangepast = [q for q in self.ids_met_vak() if self.gewijzigd(q)]
        if not aangepast:
            if os.path.exists(pad):
                os.remove(pad)
        else:
            with open(pad, "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["id", "start", "eind"])
                for q in aangepast:
                    w.writerow([q, "%.3f" % self.vak[q][0], "%.3f" % self.vak[q][1]])
        vr = os.path.join(f, "vragen.csv")
        orig = os.path.join(f, "vragen_origineel.csv")
        wpad = os.path.join(f, "verwijderde_vragen.csv")
        if self.weg:
            with open(wpad, "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["id"])
                for q in sorted(self.weg):
                    w.writerow([q])
        elif os.path.exists(wpad):
            os.remove(wpad)
        if (aangepast or self.weg) and not os.path.exists(orig):
            shutil.copyfile(vr, orig)
        recs = {r.id: r for r in self.recs()}
        kop = list(self.kop)
        ext_keys = [k for k, m in L.METING.items() if m["agg"] == "ext"]
        for k in ext_keys:
            if k not in kop:
                kop.append(k)
        with open(vr + ".tmp", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=kop)
            w.writeheader()
            for r in self.rijen:
                qid = int(r["id"])
                nieuw = dict(r)
                rec = recs[qid]
                if self.gewijzigd(qid):
                    a, b = self.vak[qid]
                    nieuw["t_beurt"], nieuw["venster_s"], nieuw["ok"] = "%.2f" % a, "%.2f" % (b - a), "1" if rec.ok else "0"
                    for k, v in rec.values.items():
                        if k in kop:
                            nieuw[k] = "" if v is None else "%.6g" % v
                    if qid in self.weg:
                        nieuw["ok"], nieuw["genegeerd"] = "0", "1"
                else:
                    if qid in self.weg:
                        nieuw["ok"], nieuw["genegeerd"] = "0", "1"
                    for k in ext_keys:                       # ook onaangepaste vragen: de externe waarden volgen de vakken
                        v = rec.values.get(k)
                        nieuw[k] = "" if v is None else "%.6g" % v
                w.writerow(nieuw)
        os.replace(vr + ".tmp", vr)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            L.run_analysis(f)
        with open(os.path.join(f, "samenvatting.txt"), "w") as fh:
            fh.write(buf.getvalue())
