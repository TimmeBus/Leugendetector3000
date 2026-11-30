#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Leugendetector 3000 - PROGRAMMA 1: NABEWERKEN
=============================================
Maakt van een ruwe sessie (de map die het opnameprogramma schreef) een NIEUWE, schone sessiemap:

  1. Bijsnijden: alleen het stuk waar de vragen echt gesteld worden (de uitleg ervoor en erna valt weg).
  2. Video en audio samenvoegen en op hetzelfde stuk bijsnijden (interview.mp4, beeld en geluid synchroon).
  3. Externe metingen (hartslag, SpO2, bloeddruk, ohm) uit een CSV erbij zetten.

De ruwe sessiemap wordt NOOIT gewijzigd: alles komt in de nieuwe map (--uit). Het opnameprogramma
(leugendetector3000.py) hoeft niet aangepast te worden en schrijft zijn gegevens ongewijzigd weg.

Gebruik (leugendetector3000.py moet in dezelfde map staan):
  python leugendetector_bewerken.py logs/testJan_20261125_163003 --uit logs/ExperimentMarijn
  python leugendetector_bewerken.py logs/testJan_... --uit logs/ExperimentMarijn --extern metingen.csv
  python leugendetector_bewerken.py logs/testJan_... --uit logs/ExperimentMarijn --van 06:10 --tot 10:30
  python leugendetector_bewerken.py logs/testJan_... --uit logs/ExperimentMarijn --niet-bijsnijden

Tijden (--van, --tot) zijn de tijden uit de tijdlijn van de RUWE sessie (mm:ss of mm:ss,xx of seconden).
In de nieuwe map begint de tijd opnieuw bij 0 (het begin van het uitgesneden stuk).
"""
import argparse
import contextlib
import csv
import io
import json
import os
import shutil
import subprocess
import sys
import wave
from datetime import datetime, timedelta

try:
    import leugendetector3000 as L          # hoofdscript: we gebruiken zijn functies, we veranderen er niets aan
except ImportError:
    sys.exit("leugendetector3000.py moet in dezelfde map staan als dit bestand.")


# ----------------------------------------------------------------------
# Hulpfuncties
# ----------------------------------------------------------------------
def lees_csv(pad):
    with open(pad, newline="") as fh:
        rd = csv.reader(fh)
        kop = next(rd, None)
        return kop, [r for r in rd if r]


def schrijf_csv(pad, kop, rijen):
    with open(pad, "w", newline="") as fh:
        w = csv.writer(fh)
        if kop is not None:
            w.writerow(kop)
        w.writerows(rijen)


def lees_tijd(tekst, meta):
    """'06:10', '06:10,5', '370' of '16:36:20' -> seconden op de klok van de ruwe sessie."""
    tekst = tekst.strip()
    if ":" not in tekst:
        return float(tekst.replace(",", "."))
    return L._tijd_naar_s(tekst, meta)


def zoek_interval(markers, meta, marge_voor, marge_na, t_eind):
    """Automatisch: van de eerste vraag tot en met het laatste afgeronde antwoord, met een kleine marge."""
    starts = [float(r[0]) for r in markers if r[1] == "vraag_start"]
    einden = [float(r[0]) for r in markers if r[1] in ("antwoord_klaar", "reactie_einde", "beurt")]
    if not starts:
        return None
    laatste = max(einden + [starts[-1]]) if einden else starts[-1] + 30.0
    return max(0.0, min(starts) - marge_voor), min(t_eind, laatste + marge_na)


def knip_rijen(rijen, kol, t0, t1):
    """Rijen waarvan kolom `kol` (tijd) in [t0, t1] valt; die kolom wordt t - t0. Andere kolommen blijven tekst (onveranderd)."""
    uit = []
    for r in rijen:
        try:
            t = float(r[kol])
        except (ValueError, IndexError):
            continue
        if t0 <= t <= t1:
            r = list(r)
            r[kol] = "%.3f" % (t - t0)
            uit.append(r)
    return uit


def laad_entries(pad):
    entries = []
    if os.path.exists(pad):
        with open(pad, newline="") as fh:
            for r in csv.DictReader(fh):
                e = L.ExtEntry(int(r["id"]), float(r["t"]), r["kanaal"], float(r["waarde1"]),
                               float(r["waarde2"]) if r.get("waarde2") else None,
                               float(r["camera_hr"]) if r.get("camera_hr") else None)
                e.deleted, e.orig = r.get("status") == "verwijderd", r.get("oorspronkelijk") or None
                entries.append(e)
    return entries


def schrijf_tijdlijn(map_):
    marks = []
    with open(os.path.join(map_, "markers.csv"), newline="") as fh:
        for r in csv.DictReader(fh):
            try:
                marks.append((float(r["t"]), r["type"], r.get("a", ""), r.get("b", "")))
            except (ValueError, KeyError):
                pass
    L.write_timeline_file(os.path.join(map_, "tijdlijn.txt"), marks, L.ext_tuples(laad_entries(os.path.join(map_, "extern.csv"))))


# ----------------------------------------------------------------------
# Stap 1: gegevens bijsnijden naar een nieuwe map
# ----------------------------------------------------------------------
def snij_gegevens(bron, uit, t0, t1):
    meta = {}
    if os.path.exists(os.path.join(bron, "meta.json")):
        with open(os.path.join(bron, "meta.json")) as fh:
            meta = json.load(fh)
    os.makedirs(uit)
    n = {}
    # video.csv en audio.csv: kolom 0 is de tijd.
    for naam in ("video.csv", "audio.csv"):
        p = os.path.join(bron, naam)
        if os.path.exists(p):
            kop, rijen = lees_csv(p)
            nieuw = knip_rijen(rijen, 0, t0, t1)
            schrijf_csv(os.path.join(uit, naam), kop, nieuw)
            n[naam] = len(nieuw)
    # markers.csv: t,type,a,b. De opnamestart-markers hebben in kolom b ook een tijd (zelfde klok): ook verschuiven.
    p = os.path.join(bron, "markers.csv")
    kop, rijen = lees_csv(p)
    nieuw = []
    for r in knip_rijen(rijen, 0, t0, t1):
        if len(r) >= 4 and r[1] in ("audio_opname_start", "video_opname_start"):
            try:
                r[3] = "%.3f" % (float(r[3]) - t0)
            except ValueError:
                pass
        nieuw.append(r)
    schrijf_csv(os.path.join(uit, "markers.csv"), kop, nieuw)
    n["markers.csv"] = len(nieuw)
    # vragen.csv: vragen die BINNEN het stuk beginnen (t_start, t_beurt verschuiven). Het id blijft gelijk.
    kop, rijen = lees_csv(os.path.join(bron, "vragen.csv"))
    i_s, i_b = kop.index("t_start"), kop.index("t_beurt")
    nieuw, buiten = [], 0
    for r in rijen:
        ts = float(r[i_s])
        if not (t0 <= ts <= t1):
            buiten += 1
            continue
        r = list(r)
        r[i_s] = "%.2f" % (ts - t0)
        if r[i_b] != "":
            r[i_b] = "%.2f" % (float(r[i_b]) - t0)
        nieuw.append(r)
    schrijf_csv(os.path.join(uit, "vragen.csv"), kop, nieuw)
    n["vragen.csv"] = len(nieuw)
    n["vragen buiten het stuk"] = buiten
    # extern.csv
    p = os.path.join(bron, "extern.csv")
    if os.path.exists(p):
        kop, rijen = lees_csv(p)
        nieuw = knip_rijen(rijen, 1, t0, t1)
        schrijf_csv(os.path.join(uit, "extern.csv"), kop, nieuw)
        n["extern.csv"] = len(nieuw)
        n["externe metingen buiten het stuk"] = len(rijen) - len(nieuw)
    # meta.json: tijd 0 van de nieuwe map hoort bij kloktijd start + (t0 - start_t) van de ruwe sessie.
    nm = dict(meta)
    if "start" in meta:
        try:
            st = datetime.fromisoformat(meta["start"])
            nm["start"] = (st + timedelta(seconds=t0 - float(meta.get("start_t", 0.0)))).isoformat(timespec="seconds")
        except ValueError:
            pass
    nm["start_t"] = 0.0
    nm["bijgesneden_uit"] = os.path.basename(os.path.normpath(bron))
    nm["bijgesneden_van_s"], nm["bijgesneden_tot_s"] = round(t0, 3), round(t1, 3)
    with open(os.path.join(uit, "meta.json"), "w") as fh:
        json.dump(nm, fh, indent=2, default=str)
    return n


# ----------------------------------------------------------------------
# Stap 2: video + audio samenvoegen EN bijsnijden (ffmpeg)
# ----------------------------------------------------------------------
def snij_media(bron, uit, t0, t1):
    """Per video_N.mp4 dat het stuk raakt: interview(_video_N).mp4 met beeld en geluid, tijd 0 = t0.
    Dezelfde synchronisatie als --samenvoegen in het hoofdscript: echte beeldsnelheid uit video_N_tijden.csv en het
    beginverschil van de audio uit markers.csv; daarbovenop wordt op [t0, t1] bijgesneden."""
    videos = sorted(f for f in os.listdir(bron) if f.startswith("video_") and f.endswith(".mp4"))
    if not videos:
        print("Geen opgenomen video (video_N.mp4) in de ruwe sessie: alleen de gegevens zijn bijgesneden.")
        return []
    ff = L.find_ffmpeg()
    if not ff:
        print("ffmpeg niet gevonden: video niet bijgesneden. Installeer het met:  brew install ffmpeg")
        return []
    starts = {}
    with open(os.path.join(bron, "markers.csv"), newline="") as fh:
        for r in csv.reader(fh):
            if len(r) >= 4 and r[1] == "audio_opname_start":
                try:
                    starts[r[2]] = float(r[3])
                except ValueError:
                    pass
    gemaakt = []
    kandidaten = []
    for vf in videos:
        base = vf[:-4]
        tp = os.path.join(bron, base + "_tijden.csv")
        if not os.path.exists(tp):
            print("Geen tijdenlijst voor", vf, "- overgeslagen.")
            continue
        _, rr = lees_csv(tp)
        ts = [float(r[1]) for r in rr if len(r) >= 2]
        if len(ts) < 2 or ts[-1] <= ts[0]:
            continue
        overlap = min(t1, ts[-1]) - max(t0, ts[0])
        if overlap > 1.0:
            kandidaten.append((vf, base, ts, overlap))
    for vf, base, ts, overlap in kandidaten:
        tv0, tv1 = ts[0], ts[-1]
        fps = (len(ts) - 1) / (tv1 - tv0)                       # echte beeldsnelheid
        best = None
        for aname, ta in starts.items():
            ap = os.path.join(bron, aname)
            if os.path.exists(ap):
                with wave.open(ap) as w:
                    dur = w.getnframes() / float(w.getframerate())
                ov = min(tv1, ta + dur) - max(tv0, ta)
                if ov > 0 and (best is None or ov > best[0]):
                    best = (ov, aname, ta, dur)
        # Videofilter: gelijke beeldsnelheid, daarna alleen [t0, t1] houden. Begint de video later dan t0, dan komt
        # er een korte stilstand (vertraging) vooraan, zodat beeld en geluid hun plek op de tijdas houden.
        vs, ve = max(0.0, t0 - tv0), t1 - tv0
        vd = max(0.0, tv0 - t0)
        vfilter = "setpts=N/(%.5f*TB),trim=start=%.4f:end=%.4f,setpts=PTS-STARTPTS+%.4f/TB" % (fps, vs, ve, vd)
        cmd = [ff, "-y", "-loglevel", "error", "-i", os.path.join(bron, vf)]
        if best is not None:
            _, aname, ta, dur = best
            a_s, a_e = max(0.0, t0 - ta), t1 - ta
            a_d = max(0.0, ta - t0)
            afilter = "atrim=start=%.4f:end=%.4f,asetpts=PTS-STARTPTS" % (a_s, a_e)
            if a_d > 0.001:
                afilter += ",adelay=%d:all=1" % round(a_d * 1000)
            cmd += ["-i", os.path.join(bron, aname), "-filter:a", afilter]
        else:
            print("Geen geluid gevonden bij %s (zette je 'Audio opnemen' aan?): alleen beeld." % vf)
        cmd += ["-filter:v", vfilter, "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p"]
        if best is not None:
            cmd += ["-c:a", "aac", "-map", "0:v:0", "-map", "1:a:0"]
        cmd += ["-t", "%.3f" % (t1 - t0)]
        naam = "interview.mp4" if len(kandidaten) == 1 else "interview_%s.mp4" % base
        cmd.append(os.path.join(uit, naam))
        print("%s%s -> %s (echte snelheid %.2f fps)" % (vf, " + " + best[1] if best else "", naam, fps))
        try:
            subprocess.run(cmd, check=True)
            gemaakt.append(naam)
        except Exception as e:
            print("ffmpeg gaf een fout:", e)
    return gemaakt


# ----------------------------------------------------------------------
# Hoofdprogramma
# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Leugendetector 3000: nabewerken (bijsnijden, samenvoegen, externe data toevoegen)")
    ap.add_argument("bron", help="ruwe sessiemap, bijv. logs/testJan_20261125_163003")
    ap.add_argument("--uit", help="nieuwe sessiemap (mag nog niet bestaan). Standaard: <bron>_interview")
    ap.add_argument("--van", help="begin van het stuk (tijd in de ruwe sessie, mm:ss of seconden). Standaard: automatisch")
    ap.add_argument("--tot", help="einde van het stuk. Standaard: automatisch")
    ap.add_argument("--marge", type=float, default=3.0, help="seconden extra voor de eerste en na de laatste vraag (standaard 3)")
    ap.add_argument("--niet-bijsnijden", action="store_true", help="de hele sessie houden (alleen kopiëren, evt. extern toevoegen)")
    ap.add_argument("--extern", metavar="BESTAND.csv", help="externe metingen toevoegen (tijd of vraag per rij, zie STAPPENPLAN)")
    ap.add_argument("--geen-media", action="store_true", help="video/audio niet samenvoegen of bijsnijden")
    args = ap.parse_args()

    bron = args.bron.rstrip("/")
    for nodig in ("vragen.csv", "markers.csv"):
        if not os.path.exists(os.path.join(bron, nodig)):
            sys.exit("Geen %s in %s: is dit een sessiemap?" % (nodig, bron))
    uit = (args.uit or bron + "_interview").rstrip("/")
    if os.path.exists(uit):
        sys.exit("De map %s bestaat al. Kies een andere naam met --uit (de ruwe sessie en bestaande mappen worden nooit overschreven)." % uit)
    if os.path.abspath(uit) == os.path.abspath(bron):
        sys.exit("--uit moet een andere map zijn dan de ruwe sessie.")
    if args.extern and not os.path.isfile(args.extern):
        sys.exit("Bestand niet gevonden: " + args.extern)

    meta = {}
    if os.path.exists(os.path.join(bron, "meta.json")):
        with open(os.path.join(bron, "meta.json")) as fh:
            meta = json.load(fh)
    _, markers = lees_csv(os.path.join(bron, "markers.csv"))
    tmax = 0.0
    for naam in ("video.csv", "audio.csv"):                  # laatste tijd in de opname
        p = os.path.join(bron, naam)
        if os.path.exists(p):
            with open(p, "rb") as fh:
                fh.seek(max(0, os.path.getsize(p) - 4096))
                last = fh.read().decode("utf-8", "ignore").strip().splitlines()[-1]
            try:
                tmax = max(tmax, float(last.split(",")[0]))
            except ValueError:
                pass
    tmax = max([tmax] + [float(r[0]) for r in markers])

    # Het te bewaren stuk bepalen.
    try:
        if args.niet_bijsnijden:
            t0, t1 = 0.0, tmax + 1.0
        else:
            auto = zoek_interval(markers, meta, args.marge, args.marge, tmax)
            if auto is None and not (args.van and args.tot):
                sys.exit("Geen vragen in de sessie gevonden. Geef zelf --van en --tot op, of gebruik --niet-bijsnijden.")
            t0 = lees_tijd(args.van, meta) if args.van else auto[0]
            t1 = lees_tijd(args.tot, meta) if args.tot else auto[1]
    except ValueError as e:
        sys.exit(str(e))
    if t1 <= t0:
        sys.exit("Het einde (%s) moet na het begin (%s) liggen." % (L.fmt_stamp(t1), L.fmt_stamp(t0)))
    print("Bewaard stuk: %s tot %s (%.0f s van de %.0f s opname)%s" % (
        L.fmt_stamp(t0), L.fmt_stamp(t1), t1 - t0, tmax, "" if (args.van or args.tot or args.niet_bijsnijden) else "  [automatisch: eerste vraag tot laatste antwoord]"))

    n = snij_gegevens(bron, uit, t0, t1)
    for k, v in n.items():
        print("  %-34s %s" % (k, v))
    schrijf_tijdlijn(uit)

    if args.extern:
        print("\nExterne metingen toevoegen (tijden en vraagnummers zoals in de NIEUWE map; zie %s):" % os.path.join(uit, "tijdlijn.txt"))
        L.importeer_extern(uit, args.extern)

    if not args.geen_media:
        print()
        snij_media(bron, uit, t0, t1)

    # Overzicht (samenvatting.txt en analyse.csv) opnieuw maken voor het uitgesneden stuk.
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        L.run_analysis(uit)
    tekst = buf.getvalue()
    with open(os.path.join(uit, "samenvatting.txt"), "w") as fh:
        fh.write(tekst)
    schrijf_tijdlijn(uit)
    print("\n" + tekst.strip().splitlines()[0])
    print("\nKlaar: %s" % uit)
    print("Terugkijken:  python leugendetector_terugkijken.py %s" % uit)
    print("Externe metingen later nog toevoegen:  python leugendetector3000.py --extern-importeren %s metingen.csv" % uit)


if __name__ == "__main__":
    main()
