#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Leugendetector 3000 - GELUID VAN DE EXTERNE VIDEO TOEVOEGEN
===========================================================
Heb je het geluid van het interview alleen in de video van de externe metingen (bijv. het WhatsApp-filmpje)? Dan haalt
dit programma daar het geluid uit, legt het op dezelfde tijd als de sessie en bewaart het in de sessiemap als
audio_extern.wav. Het terugkijkprogramma speelt dat bestand af, gelijk met de grafiek. Staat er ook een interview.mp4 in
de map (van leugendetector_bewerken.py), dan komt daar een versie van met dit geluid: interview_met_extern_geluid.mp4.

De synchronisatie komt uit het invulprogramma: leugendetector_extern_maken.py bewaarde bij het invullen naast je CSV
een bestandje <csv>.sync.json (het moment in de video dat de eerste vraag begon). Dat hergebruiken we, dus je hoeft
niet nog een keer te synchroniseren. Is de map daarna bijgesneden, dan rekent het programma dat zelf mee.

Gebruik (leugendetector3000.py moet in dezelfde map staan; ffmpeg is nodig: brew install ffmpeg):
  python leugendetector_geluid_toevoegen.py logs/ExperimentLogs/ExperimentMarijn ~/Downloads/FilmpjeMarijn.mp4 --metingen metingen/Marijn.csv

--metingen  de CSV die je bij het invullen gebruikte (--uit van leugendetector_extern_maken.py)
--sync-tijd  alternatief zonder die CSV: 'videotijd=sessietijd' op hetzelfde moment, bijv. 02:10=00:03 (in de tijd van
             DEZE map: 00:03 is dan de eerste vraag als die op 3 s begint)
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import wave

try:
    import leugendetector3000 as L
except ImportError:
    sys.exit("leugendetector3000.py moet in dezelfde map staan als dit bestand.")

MARGE = 1.5            # seconden verschil dat we nog 'dezelfde eerste vraag' noemen


def eerste_vraag_tijd(map_):
    with open(os.path.join(map_, "markers.csv"), newline="") as fh:
        for r in csv.DictReader(fh):
            if r.get("type") == "vraag_start":
                return float(r["t"])
    raise ValueError("geen vraag gevonden in %s/markers.csv" % map_)


def map_duur(map_):
    """Lengte van de sessie in seconden: laatste tijd in video.csv, audio.csv of markers.csv."""
    tmax = 0.0
    for naam in ("video.csv", "audio.csv", "markers.csv"):
        p = os.path.join(map_, naam)
        if os.path.exists(p) and os.path.getsize(p) > 0:
            with open(p, "rb") as fh:
                fh.seek(max(0, os.path.getsize(p) - 4096))
                regels = fh.read().decode("utf-8", "ignore").strip().splitlines()
            for regel in reversed(regels):
                try:
                    tmax = max(tmax, float(regel.split(",")[0]))
                    break
                except ValueError:
                    continue
    return tmax


def sessie_sync(map_, anker_video, t_sync):
    """(anker_video, t_sync) -> (videotijd, tijd in DEZE map). De sync kan gemaakt zijn tegen de ruwe map terwijl de map
    daarna bijgesneden is: dan is de eerste vraag in deze map eerder. Dat herkennen we aan de tijd van de eerste vraag."""
    f1 = eerste_vraag_tijd(map_)
    c0 = 0.0
    try:
        with open(os.path.join(map_, "meta.json")) as fh:
            c0 = float(json.load(fh).get("bijgesneden_van_s", 0.0))
    except (OSError, ValueError):
        pass
    if abs(t_sync - f1) <= MARGE:
        return anker_video, t_sync, "de sync hoort bij deze map"
    if c0 and abs(t_sync - (f1 + c0)) <= MARGE:
        return anker_video, t_sync - c0, "de sync was gemaakt tegen de ruwe map; %.1f s bijsnijden verrekend" % c0
    return anker_video, t_sync, ("LET OP: de eerste vraag begint in deze map op %.1f s, maar de sync zegt %.1f s. "
                                 "We gebruiken de sync zoals hij is." % (f1, t_sync))


def maak_audio(video, uit_wav, v_start, duur, ff):
    """Haalt de audio uit video, begint op videotijd v_start (mag negatief: dan stilte ervoor) en is precies 'duur' lang."""
    if v_start >= 0:
        filt = "atrim=start=%.4f,asetpts=PTS-STARTPTS" % v_start
    else:
        filt = "adelay=%d:all=1" % round(-v_start * 1000)
    filt += ",apad"
    cmd = [ff, "-y", "-loglevel", "error", "-i", video, "-vn", "-ac", "1", "-ar", "48000", "-filter:a", filt,
           "-t", "%.3f" % duur, uit_wav]
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser(description="Leugendetector 3000: geluid van de externe video aan een sessie toevoegen")
    ap.add_argument("map", help="sessiemap (ruw of bijgesneden)")
    ap.add_argument("video", help="de video (met geluid) van de externe metingen")
    ap.add_argument("--metingen", help="CSV die je met leugendetector_extern_maken.py maakte (daarnaast staat <csv>.sync.json)")
    ap.add_argument("--sync-tijd", help="videotijd=sessietijd, bijv. 02:10=00:03")
    args = ap.parse_args()
    folder = args.map.rstrip("/")
    if not os.path.exists(os.path.join(folder, "markers.csv")):
        sys.exit("Geen markers.csv in %s: is dit een sessiemap?" % folder)
    if not os.path.isfile(args.video):
        sys.exit("Video niet gevonden: " + args.video)
    ff = L.find_ffmpeg()
    if not ff:
        sys.exit("ffmpeg niet gevonden. Installeer het met:  brew install ffmpeg")
    try:
        if args.sync_tijd:
            a, _, b = args.sync_tijd.partition("=")
            if not b:
                sys.exit("--sync-tijd moet de vorm videotijd=sessietijd hebben, bijv. 02:10=00:03")
            anker, tsync, uitleg = L._tijd_naar_s(a, {}), L._tijd_naar_s(b, {}), "sync zoals opgegeven"
        elif args.metingen:
            pad = args.metingen + ".sync.json"
            if not os.path.exists(pad):
                sys.exit("Geen %s gevonden. Gebruik dezelfde CSV als bij het invullen, of --sync-tijd." % pad)
            with open(pad) as fh:
                js = json.load(fh)
            anker, tsync, uitleg = sessie_sync(folder, float(js["anker_video_s"]), float(js["t_eerste_vraag_s"]))
        else:
            sys.exit("Geef --metingen <csv> of --sync-tijd videotijd=sessietijd op.")
    except (ValueError, KeyError, OSError) as e:
        sys.exit(str(e))
    print("Sync:", uitleg)
    # Videotijd v hoort bij sessietijd s = tsync + (v - anker). Sessietijd 0 is dus videotijd anker - tsync.
    v0 = anker - tsync
    duur = map_duur(folder) + 1.0
    print("Sessie duurt %.0f s; het geluid begint in de video op %.1f s%s." % (duur, v0, " (stilte ervoor opgevuld)" if v0 < 0 else ""))
    uit = os.path.join(folder, "audio_extern.wav")
    if os.path.exists(uit):
        os.replace(uit, uit + ".oud")
    try:
        maak_audio(args.video, uit, v0, duur, ff)
    except Exception as e:
        sys.exit("ffmpeg gaf een fout (heeft de video wel geluid?): %s" % e)
    print("Gemaakt:", uit)
    iv = os.path.join(folder, "interview.mp4")
    if os.path.exists(iv):
        out = os.path.join(folder, "interview_met_extern_geluid.mp4")
        subprocess.run([ff, "-y", "-loglevel", "error", "-i", iv, "-i", uit, "-map", "0:v:0", "-map", "1:a:0",
                        "-c:v", "copy", "-c:a", "aac", "-shortest", out], check=True)
        print("Gemaakt:", out)
    try:
        mp = os.path.join(folder, "meta.json")
        meta = {}
        if os.path.exists(mp):
            with open(mp) as fh:
                meta = json.load(fh)
        meta["extern_geluid"] = {"bestand": os.path.basename(args.video), "videotijd_bij_sessie_0_s": round(v0, 3)}
        with open(mp, "w") as fh:
            json.dump(meta, fh, indent=2, default=str)
    except (OSError, ValueError):
        pass
    print("\nTerugkijken met geluid:  python leugendetector_terugkijken.py %s" % folder)


if __name__ == "__main__":
    main()
