#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Leugendetector 3000 - SOORT VAN EEN VRAAG WIJZIGEN
==================================================
Verkeerde soort aangeklikt tijdens de sessie (bijv. een controlevraag die als irrelevant is opgeslagen)? Met één
opdracht verander je die achteraf. Alles wat ervan afhangt wordt opnieuw gemaakt (vergelijking, tijdlijn, analyse).

Gebruik (leugendetector3000.py moet in dezelfde map staan):
  python leugendetector_soort_wijzigen.py logs/ExperimentLogs/ExperimentTim 8 C

  map     de sessiemap
  nummer  het vraagnummer (#8 in de tijdlijn en in de tabellen)
  soort   C = controle, I = irrelevant, R = relevant

Veilig: de eerste keer komt er een kopie van de bestanden die veranderen in de map 'backup_voor_soortwijziging'.
De opgenomen metingen (video.csv, audio.csv) blijven gelijk; alleen het label van de vraag verandert.
"""
import argparse
import contextlib
import csv
import io
import os
import shutil
import sys

try:
    import leugendetector3000 as L
except ImportError:
    sys.exit("leugendetector3000.py moet in dezelfde map staan als dit bestand.")

BESTANDEN = ("vragen.csv", "vragen_origineel.csv", "markers.csv", "video.csv", "audio.csv", "tijdlijn.txt", "samenvatting.txt", "analyse.csv")


def wijzig_csv(pad, fn):
    """Schrijft pad opnieuw (via een tijdelijk bestand) met fn(rij) op elke rij. -> aantal gewijzigde rijen."""
    n = 0
    with open(pad, newline="") as fin, open(pad + ".tmp", "w", newline="") as fout:
        rd, wr = csv.reader(fin), csv.writer(fout)
        for rij in rd:
            nieuw = fn(rij)
            if nieuw is not rij:
                n += 1
            wr.writerow(nieuw)
    os.replace(pad + ".tmp", pad)
    return n


def main():
    ap = argparse.ArgumentParser(description="Leugendetector 3000: de soort (C/I/R) van een vraag wijzigen")
    ap.add_argument("map", help="sessiemap")
    ap.add_argument("nummer", type=int, help="vraagnummer")
    ap.add_argument("soort", help="C (controle), I (irrelevant) of R (relevant)")
    args = ap.parse_args()
    folder, qid, nieuw = args.map.rstrip("/"), args.nummer, args.soort.strip().upper()
    if nieuw not in ("C", "I", "R"):
        sys.exit("De soort moet C, I of R zijn.")
    vr = os.path.join(folder, "vragen.csv")
    if not os.path.exists(vr):
        sys.exit("Geen vragen.csv in %s: is dit een sessiemap?" % folder)
    with open(vr, newline="") as fh:
        oud = {int(r["id"]): r["soort"] for r in csv.DictReader(fh)}
    if qid not in oud:
        sys.exit("Vraag #%d bestaat niet in deze sessie (vragen: %s)." % (qid, ", ".join(str(q) for q in sorted(oud))))
    if oud[qid] == nieuw:
        sys.exit("Vraag #%d is al %s; niets te doen." % (qid, nieuw))
    vorig = oud[qid]
    # Eenmalig een kopie van alles wat verandert.
    bk = os.path.join(folder, "backup_voor_soortwijziging")
    if not os.path.exists(bk):
        os.makedirs(bk)
        for b in BESTANDEN:
            if os.path.exists(os.path.join(folder, b)):
                shutil.copyfile(os.path.join(folder, b), os.path.join(bk, b))
    gedaan = {}
    for b in ("vragen.csv", "vragen_origineel.csv"):
        p = os.path.join(folder, b)
        if os.path.exists(p):
            kop = next(csv.reader(open(p, newline="")))
            i_id, i_s = kop.index("id"), kop.index("soort")

            def f(r, i_id=i_id, i_s=i_s):
                if r and r[i_id] == str(qid) and r[i_s] != nieuw:
                    r = list(r)
                    r[i_s] = nieuw
                return r
            gedaan[b] = wijzig_csv(p, f)
    p = os.path.join(folder, "markers.csv")      # t,type,a,b: bij vraag_start is a de soort en b '<nummer>|<notitie>'
    gedaan["markers.csv"] = wijzig_csv(p, lambda r: (list(r[:2]) + [nieuw] + list(r[3:])) if (
        len(r) >= 4 and r[1] == "vraag_start" and r[3].split("|")[0] == str(qid)) else r)
    for b in ("video.csv", "audio.csv"):
        p = os.path.join(folder, b)
        if os.path.exists(p):
            kop = next(csv.reader(open(p, newline="")))
            if "q_id" in kop and "q_kind" in kop:
                i_id, i_k = kop.index("q_id"), kop.index("q_kind")
                gedaan[b] = wijzig_csv(p, lambda r, i_id=i_id, i_k=i_k: (r[:i_k] + [nieuw] + r[i_k + 1:]) if (
                    len(r) > max(i_id, i_k) and r[i_id] == str(qid)) else r)
    # Opnieuw maken: tijdlijn.txt en samenvatting.txt/analyse.csv (de vergelijking in het terugkijkprogramma rekent zelf opnieuw).
    marks = []
    with open(os.path.join(folder, "markers.csv"), newline="") as fh:
        for r in csv.DictReader(fh):
            try:
                marks.append((float(r["t"]), r["type"], r.get("a", ""), r.get("b", "")))
            except (ValueError, KeyError):
                pass
    entries = []
    ep = os.path.join(folder, "extern.csv")
    if os.path.exists(ep):
        with open(ep, newline="") as fh:
            for r in csv.DictReader(fh):
                e = L.ExtEntry(int(r["id"]), float(r["t"]), r["kanaal"], float(r["waarde1"]),
                               float(r["waarde2"]) if r.get("waarde2") else None,
                               float(r["camera_hr"]) if r.get("camera_hr") else None)
                e.deleted, e.orig = r.get("status") == "verwijderd", r.get("oorspronkelijk") or None
                entries.append(e)
    L.write_timeline_file(os.path.join(folder, "tijdlijn.txt"), marks, L.ext_tuples(entries))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        L.run_analysis(folder)
    with open(os.path.join(folder, "samenvatting.txt"), "w") as fh:
        fh.write(buf.getvalue())
    print("Vraag #%d: %s -> %s" % (qid, L.KIND_NAME[vorig], L.KIND_NAME[nieuw]))
    print("Aangepast:", ", ".join("%s (%d rijen)" % (k, v) for k, v in gedaan.items() if v))
    print(buf.getvalue().strip().splitlines()[0])
    print("Kopie van de oude bestanden: %s" % bk)
    print("Let op: bij het invullen van externe metingen per vraag (C1, R2...) schuiven de nummers door deze wijziging.")


if __name__ == "__main__":
    main()
