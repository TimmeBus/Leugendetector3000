#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
leugendetector3000.py  -  Meet gedrags- en stemindicatoren en vergelijkt ze per vraagtype.

WAT:    Een dashboard (PyQt6) dat live meet:  OGEN, GEZICHT, STEM, GEDRAG, ADEMHALING en HARTSLAG
        (video via iPhone/webcam, audio via de microfoon) en alles opslaat voor later.
WAAROM: Je vergelijkt de reactie op RELEVANTE vragen met de reactie op CONTROLEVRAGEN
        (irrelevante vragen = algemene baseline). ROOD/GROEN = hoeveel een meting afwijkt
        van jouw controlevragen.
HOE:    camera -> MediaPipe -> VideoAnalyzer ---\\
        microfoon -> AudioAnalyzer -------------+--> Session (vragen, opslag, afwijking) --> dashboard

KAART VAN DE CODE (de nummers zijn de sectiekoppen verderop; zoek op "# 9." enzovoort):
    1  Instellingen: alle drempels bovenaan     2  METINGEN-register: één regel per meting (naam, sectie, bron,
                                                   hoe samengevat, soort grafiek) - de rest van het programma leest dit
    3-4  Gezichtspunten + features (ruwe getallen)    5-7b  Detectors: knipperen, blik, handen, schouders/ademhaling, hartslag
    8  VideoAnalyzer: kalibratie + alle videometingen per frame     9  AudioAnalyzer: alle stemmetingen per 20 ms
    10 MicWorker (microfoon-thread)        15-16 Tracker + VideoWorker (camera-threads)
    11 Vragen, samenvatting, afwijking (z-scores, het kleurensysteem)     12 RingSeries: korte geschiedenis voor grafieken
    13 Session: het "geheugen" (vragen, beurten, CSV-opslag)     14 --analyse (achteraf)
    17 Dashboard-bouwstenen     17b Polygraaf-grafiek     17c Tijdlijn     18-20 Hoofdvenster, acties, verversen
    22 --bekijk (terugkijken)     21 main(): opdrachtregel en opstarten
DRAADJES (threads): camera-capture, camera-analyse, microfoon-callback, microfoon-analyse en het venster. Ze delen
alleen de Session (met een slot) en één klok, now() = seconden sinds het starten, zodat video en audio synchroon zijn.

STARTEN (zie ook STAPPENPLAN.md):
    python leugendetector3000.py                          gewoon starten (camera 0, microfoon standaard)
    python leugendetector3000.py --naam testJan           geef de opname een naam (map logs/testJan_<datum>_<tijd>)
    python leugendetector3000.py --input 1                camera 1 (bijv. iPhone via Continuity Camera)
    python leugendetector3000.py --camera-lijst           toon welke camera's er zijn
    python leugendetector3000.py --audio-lijst            toon welke microfoons er zijn
    python leugendetector3000.py --audio-device 2         kies microfoon nummer 2
    python leugendetector3000.py --opslaan-video --opslaan-audio     ook video (mp4) en audio (wav) bewaren
    python leugendetector3000.py --rotate 90              beeld draaien (90/180/270), bijv. bij verticaal filmen
    python leugendetector3000.py --flip                   beeld horizontaal omdraaien (spiegelen); ook toets S in het venster
    python leugendetector3000.py --samenvoegen logs/sessie_XXX   opgenomen video + audio samenvoegen tot één mp4 (via ffmpeg)
    python leugendetector3000.py --video-delay 0.2        camera loopt 0,2 s achter op het geluid (Continuity Camera)
    python leugendetector3000.py --calib-seconds 20       duur kalibratie
    python leugendetector3000.py --geen-audio             alleen video (bijv. met videobestand als --input)
    python leugendetector3000.py --analyse logs/sessie_XXX                    sessie achteraf analyseren
    python leugendetector3000.py --analyse logs/sessie_A logs/sessie_B   meerdere sessies samen
    python leugendetector3000.py --bekijk logs/sessie_XXX    terugkijken: polygraaf-grafiek met scrollen en zoomen
    python leugendetector3000.py --analyse logs/sessie_XXX --zonder blink,f0  zonder bepaalde indicatoren

TOETSEN IN HET VENSTER (werken niet terwijl je in het notitieveld typt):
    r = relevante vraag      i = irrelevante vraag      c = controlevraag      0 of Esc = pauze
    Spatie = wissel  "afnemer praat"  <->  "testpersoon praat"   (start/stopt het antwoordvenster)
    l = leugen-geluid (LieSFX.mp3)   t = waar-geluid (TrueSFX.mp3)   (mp3's naast dit script)
    x = vorige vraag negeren/herstellen   k = opnieuw kalibreren   m = mesh aan/uit   Instellingen-knop = metingen aan/uit
Tijdens een sessie: r/i/c -> vraag stellen -> Spatie zodra de vraag klaar is en de testpersoon
begint -> Spatie (of volgende r/i/c) zodra het antwoord klaar is.

OPGESLAGEN (map logs/sessie_<datum>/):
    video.csv   per videoframe alle metingen      audio.csv   per 20 ms alle stemmetingen
    markers.csv vragen, beurten, knipperen, reactietijd, ...   vragen.csv  samenvatting per vraag
    extern.csv  handmatig ingevoerde metingen (vingerklem, bloeddruk) met correcties
    meta.json   instellingen + kalibratie         video.mp4 / audio.wav  alleen als je dat aanzet

BELANGRIJK: alle drempels zijn STARTWAARDEN die nog niet op echte opnames zijn getest.
"""

import os
import warnings

# Stilte: MediaPipe/protobuf geeft de (ongevaarlijke) waarschuwing "SymbolDatabase.GetPrototype() is deprecated"
# bij elk frame, en TensorFlow/absl praten ook veel. Dit is alleen ruis; metingen veranderen er niet door.
# Moet vóór het importeren van mediapipe gebeuren (dat gebeurt pas later, in Tracker).
warnings.filterwarnings("ignore")
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import argparse
import csv
import json
import math
import os
import queue
import re
import subprocess
import sys
import threading
import time
import wave
from collections import deque
from datetime import datetime, timedelta

import cv2
import numpy as np
from scipy.signal import butter, find_peaks, filtfilt

# cv2 zet soms een eigen Qt-pad; dat botst met PyQt6. Weghalen voor we PyQt6 laden.
os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)

try:
    import sounddevice as sd
except Exception:                      # niet geinstalleerd of geen PortAudio
    sd = None
try:
    import parselmouth
    from parselmouth.praat import call as praat_call
except Exception:                      # optioneel: voor jitter, shimmer en HNR
    parselmouth = None

try:
    from PyQt6 import QtCore, QtGui, QtWidgets
    import pyqtgraph as pg
except Exception as _e:                # de analyse-modus werkt ook zonder, de rest niet
    class _QtLeeg:
        """Vervanger als PyQt6/pyqtgraph ontbreken: elke naam (QWidget, AxisItem, ...) wordt een lege klasse, zodat
        het bestand toch importeert en --analyse (zonder venster) werkt. Een venster openen geeft een nette melding."""
        def __getattr__(self, naam):
            return type(naam, (object,), {"__init__": lambda self, *a, **k: None})
    QtCore = QtGui = QtWidgets = pg = _QtLeeg()
    _QT_ERROR = _e
else:
    _QT_ERROR = None

T0 = time.perf_counter()               # nulpunt van de tijd voor ALLES (video, audio, markeringen)


def now():
    """Seconden sinds het starten van het programma. Eén klok voor video, audio en markeringen."""
    return time.perf_counter() - T0


# ======================================================================
# 1. INSTELLINGEN
# ----------------------------------------------------------------------
# WAT:    Alle getallen die je kunt bijstellen, op één plek.
# WAAROM: Dan hoef je niet door de code te zoeken als iets te gevoelig of te traag is.
# HOE:    Gewone constanten; de uitleg staat bij elke regel.
# ======================================================================

CALIB_SECONDS = 20.0         # kalibratie: neutraal in de camera kijken, normaal knipperen, NIET praten
MIN_CALIB_FRAMES = 80        # minimaal aantal bruikbare frames voor een geldige kalibratie

# --- oogleden / knipperen (verhouding t.o.v. jouw open-oog-waarde) ---
EYE_CLOSE_RATIO, EYE_OPEN_RATIO = 0.55, 0.70    # dicht onder 55%, weer open boven 70% (hysterese)
BLINK_MIN_S, BLINK_MAX_S = 0.04, 0.60           # korter = ruis, langer = ogen dicht (geen knipper)
# --- blikverandering ---
GAZE_JUMP, GAZE_WINDOW_S, GAZE_REFRACTORY_S = 0.08, 0.40, 0.80
# --- geldigheid (graden t.o.v. kalibratie) ---
MAX_YAW, MAX_PITCH, MAX_ROLL, MAX_YAW_GAZE = 35.0, 25.0, 35.0, 20.0
# --- mond ---
LIP_CLOSED_MAX = 0.03        # lipcompressie telt alleen als lipspleet < 3% van de oogafstand
# --- pupil (experimenteel) ---
CAMERA_RES = "1920x1080"     # gevraagde cameraresolutie (breedte x hoogte); de camera kiest de dichtstbijzijnde die hij kan. Hoger = scherper (pupil!), maar zwaarder: zakt de fps onder ~20, zet dan "1280x720"
PUPIL_MIN_IRIS_PX = 14       # iris moet minstens zoveel pixels breed zijn (een iris is op 1280x720 vaak maar ~20 px)
PUPIL_MIN_CONTRAST = 12      # minimaal grijswaardeverschil pupil/iris (donkere ogen geven weinig contrast)
PUPIL_GOOD_IRIS_PX = 34      # iris zo breed (of breder) = volle zekerheid voor de grootte
PUPIL_GOOD_CONTRAST = 40     # contrast zo groot (of groter) = volle zekerheid voor het contrast
PUPIL_MIN_Q = 0.10           # onder deze zekerheid (0-1) geen pupilwaarde meer ("--")
PUPIL_Q_COMPARE = 0.50       # onder deze zekerheid is de lijn in de grafiek half doorzichtig EN telt hij niet mee in de vergelijking
BEELD_OMDRAAIEN = True       # True = camerabeeld horizontaal omdraaien (spiegelen), ook voor analyse en opname; ook met --flip of toets S
# --- handen ---
OCCLUSION_RADIUS = 0.20      # vinger dichter dan 20% van de oogafstand bij een landmark = meting ongeldig
FIDGET_ON, FIDGET_OFF, FIDGET_MIN_S = 1.2, 0.7, 0.5   # friemelen aan/uit (vingertop-snelheid, hysterese)
# --- schouders / verzitten / ademhaling ---
SHIFT_DISP, SHIFT_REFRACTORY_S = 0.12, 2.0   # verzitten: schouders >= 12% schouderbreedte in 1 s
POSE_EVERY = 2               # Pose-model elk 2e frame (spaart rekentijd op de M1)
BREATH_WINDOW_S = 30.0       # venster voor ademhalingsfrequentie
BREATH_BAND = (0.10, 0.70)   # Hz = 6 tot 42 ademhalingen per minuut
BREATH_MIN_Q = 0.60          # kwaliteit (0-1) onder deze waarde: frequentie ongeldig ("--")
# --- audio ---
F0_MIN, F0_MAX = 70.0, 1000.0 # zoekbereik toonhoogte (Hz); 1000 = ook zang/piano (stem zelf: tot ~400)
F0_VOICED_R = 0.35           # minimale autocorrelatie-"zekerheid" om stem te noemen
AUDIO_HOP_S = 0.02           # één stemmeting per 20 ms
SPEECH_MARGIN_DB = 12.0      # spraak = zoveel dB boven de ruisvloer
SPEECH_HANG_S, SPEECH_MIN_S = 0.40, 0.12   # spraak blijft 0,4 s "aan"; korter dan 0,12 s telt niet
RESP_END_SILENCE_S = 1.2     # antwoord is klaar na zoveel seconden stilte
# --- vragen / vergelijking ---
ANSWER_MAX_S = 20.0          # antwoordvenster telt maximaal 20 s mee
MIN_ANSWER_S = 2.0           # korter antwoord = vraag telt niet mee
MIN_CONTROL, MIN_IRRELEVANT = 2, 1   # zoveel afgeronde vragen nodig voordat kleuren verschijnen
REL_FLOOR = 0.05             # spreiding is minstens 5% van het controlegemiddelde
REL_FLOOR_UIT = {"spo2_ext"}  # meting zonder die 5%-regel: SpO2 ligt rond 98, 5% daarvan (~5 punt) zou elke daling onzichtbaar maken
Z_CAP = 4.0                  # afwijkingen boven 4 sd tellen als 4 in de totaalscore
MIN_INDICATORS_FOR_SCORE = 3
MIC_QUEUE_MAX = 600          # max. aantal audioblokken (1024 samples) in de wachtrij voordat blokken worden overgeslagen
RT_CARRY_MAX_S = 1.5         # stond de spraak al aan bij het begin van het antwoordvenster en blijft hij zo lang doorgaan: dan is het antwoord direct begonnen
EXT_NA_S = 45.0              # een externe meting hoort bij de vraag waarin of tot zoveel s na het antwoord je hem intypt
TOON_LEUGENMETER = False     # True = de groen-rode leugenmeter onder het beeld staat bij het starten zichtbaar (aan/uit met vinkje of toets G)

# ======================================================================
# 2. HET METINGEN-REGISTER
# ----------------------------------------------------------------------
# WAT:    Eén lijst met alles wat het programma meet.
# WAAROM: Dashboard, opslag en vergelijking lezen allemaal deze lijst; een meting
#         toevoegen of schrappen kan dus op één plek.
# HOE:    (key, label, sectie, bron, agg, plot, min_scale)
#   agg  = hoe een antwoordvenster tot één getal wordt samengevat:
#          mean (gemiddelde) | std (hoeveel beweging) | rate (events per minuut) |
#          frac (fractie van de tijd actief) | single (één waarde per vraag) | none
#   plot = lijn (grafiek) | event / state (op de tijdlijn)
#   min_scale = kleinste spreiding waarmee we delen (voorkomt absurde z-scores)
# ======================================================================

METINGEN = [
    ("ear",       "Oogopening",              "OGEN",       "video", "mean",   "lijn",  0.010),
    ("pupil",     "Pupil/iris-ratio (experimenteel)", "OGEN",    "video", "mean",   "lijn",  0.030),
    ("blink",     "Knipperen /min",         "OGEN",       "video", "rate",   "event", 3.0),
    ("gaze_h",    "Blik horizontaal (variatie)",   "OGEN",       "video", "std",    "lijn",  0.010),
    ("gaze_v",    "Blik verticaal (variatie)",     "OGEN",       "video", "std",    "lijn",  0.010),
    ("gaze_chg",  "Blikverandering /min",          "OGEN",       "video", "rate",   "event", 2.0),
    ("brow",      "Wenkbrauwen hoogte",    "GEZICHT",    "video", "mean",   "lijn",  0.010),
    ("frown",     "Fronsen",                 "GEZICHT",    "video", "mean",   "lijn",  0.010),
    ("lipc",      "Lipcompressie",                 "GEZICHT",    "video", "mean",   "lijn",  0.020),
    ("redness",   "Gezichtsrood (a*, t.o.v. achtergrond)", "GEZICHT", "video", "mean", "lijn", 0.30),
    ("smile",     "Glimlach",               "GEZICHT",    "video", "mean",   "lijn",  0.010),
    ("head_off",  "Hoofd t.o.v. camera (graden)",  "GEZICHT",    "video", "mean",   "lijn",  1.500),
    ("f0",        "Toonhoogte (Hz)",               "STEM",       "audio", "mean",   "lijn",  5.0),
    ("db",        "Volume (dBFS)",                 "STEM",       "audio", "mean",   "lijn",  1.5),
    ("alpha",     "Stemspanning (alpha-ratio dB)", "STEM",       "audio", "mean",   "lijn",  1.5),
    ("hnr",       "Stemhelderheid (HNR dB)",       "STEM",       "audio", "mean",   "lijn",  1.5),
    ("jitter",    "Stemtrilling (jitter %)",       "STEM",       "audio", "mean",   "lijn",  0.10),
    ("shimmer",   "Stemtrilling (shimmer %)",      "STEM",       "audio", "mean",   "lijn",  0.50),
    ("rate",      "Spreeksnelheid (lettergr./s)",  "STEM",       "audio", "mean",   "lijn",  0.40),
    ("rt",        "Reactietijd (s)",               "STEM",       "audio", "single", "event", 0.30),
    ("resp_len",  "Lengte reactie (s)",            "STEM",       "audio", "single", "event", 1.00),
    ("yaw",       "Hoofd links/rechts (graden)",   "GEDRAG",     "video", "std",    "lijn",  1.0),
    ("pitch",     "Hoofd omhoog/omlaag (graden)",  "GEDRAG",     "video", "std",    "lijn",  1.0),
    ("roll",      "Hoofd schuin (graden)",         "GEDRAG",     "video", "std",    "lijn",  1.0),
    ("shift_v",   "Schouderbeweging",              "GEDRAG",     "video", "mean",   "lijn",  0.020),
    ("shift",     "Verzitten /min",                "GEDRAG",     "video", "rate",   "event", 1.0),
    ("fidget",    "Friemelen vingers (snelheid)",  "GEDRAG",     "video", "mean",   "lijn",  0.100),
    ("fidget_on", "Friemelen (aandeel tijd)",      "GEDRAG",     "video", "frac",   "state", 0.050),
    ("hand_move", "Handgebaren (grootte)",         "GEDRAG",     "video", "mean",   "lijn",  0.100),
    ("hand_face", "Hand voor gezicht (aandeel)",   "GEDRAG",     "video", "frac",   "state", 0.050),
    ("breath",    "Ademhaling (golfvorm)",         "ADEMHALING", "video", "none",   "lijn",  1.0),
    ("breath_rate", "Ademhalingsfrequentie /min",  "ADEMHALING", "video", "mean",   "lijn",  1.5),
    ("hr",        "Hartslag (rPPG) /min",          "HARTSLAG",   "video", "mean",   "lijn",  3.0),
    # Externe metingen (met de hand ingevoerd; losse punten). agg "ext": per vraag het gemiddelde van de invoeren
    # die bij die vraag horen (zie Session.ext_per_vraag); die tellen dan mee in de vergelijking:
    ("hr_ext",    "Hartslag extern (vinger/horloge) bpm", "EXTERN", "extern", "ext", "punt", 2.0),
    ("spo2_ext",  "SpO2 extern %",                 "EXTERN",     "extern", "ext",   "punt",  1.0),
    ("bp_sys",    "Bloeddruk boven (mmHg)",        "EXTERN",     "extern", "ext",   "punt",  5.0),
    ("bp_dia",    "Bloeddruk onder (mmHg)",        "EXTERN",     "extern", "ext",   "punt",  3.0),
    ("gsr",       "Huidgeleiding extern (uS)",     "EXTERN",     "extern", "ext",   "punt",  0.1),
]
METING = {m[0]: dict(key=m[0], label=m[1], sec=m[2], bron=m[3], agg=m[4], plot=m[5], scale=m[6])
          for m in METINGEN}
SECTIES = ["OGEN", "GEZICHT", "STEM", "GEDRAG", "ADEMHALING", "HARTSLAG", "EXTERN"]
# ----------------------------------------------------------------------
# WELKE METINGEN STAAN BIJ HET STARTEN AAN?  Pas hier True/False aan.
#   True  = zichtbaar in grafiek en tabellen, en telt mee in de totaalscore
#   False = verborgen en telt niet mee in de score, maar wordt WEL altijd gemeten en opgeslagen
#           (dus achteraf kun je hem nog steeds bekijken of meenemen met --analyse).
# In het venster kun je via 'Instellingen' tijdelijk iets anders kiezen; dat geldt tot je het programma sluit.
# ----------------------------------------------------------------------
AAN_BIJ_START = {
    "ear":         True,    # Oogopening
    "pupil":       True,    # Pupil/iris-ratio 
    "blink":       True,    # Knipperen /min
    "gaze_h":      True,    # Blik horizontaal (variatie)
    "gaze_v":      True,    # Blik verticaal (variatie)
    "gaze_chg":    True,    # Blikverandering /min
    "brow":        True,    # Wenkbrauwen hoogte
    "frown":       True,    # Fronsen
    "lipc":        True,    # Lipcompressie
    "redness":     True,    # Gezichtsrood (a*, t.o.v. achtergrond)
    "smile":       True,    # Glimlach
    "head_off":    True,    # Hoofd t.o.v. camera (graden)
    "f0":          True,    # Toonhoogte (Hz)
    "db":          True,    # Volume (dBFS)
    "alpha":       True,    # Stemspanning (alpha-ratio dB)
    "hnr":         True,    # Stemhelderheid (HNR dB)
    "jitter":      False,    # Stemtrilling (jitter %)
    "shimmer":     False,    # Stemtrilling (shimmer %)
    "rate":        True,    # Spreeksnelheid (lettergr./s)
    "rt":          True,    # Reactietijd (s)
    "resp_len":    True,    # Lengte reactie (s)
    "yaw":         True,    # Hoofd links/rechts (graden)
    "pitch":       True,    # Hoofd omhoog/omlaag (graden)
    "roll":        True,    # Hoofd schuin (graden)
    "shift_v":     True,    # Schouderbeweging
    "shift":       False,    # Verzitten /min
    "fidget":      False,    # Friemelen vingers (snelheid) (uit: handen niet in beeld)
    "fidget_on":   False,    # Friemelen (aandeel tijd) (uit: handen niet in beeld)
    "hand_move":   False,    # Handgebaren (grootte) (uit: handen niet in beeld)
    "hand_face":   False,    # Hand voor gezicht (aandeel)
    "breath":      False,    # Ademhaling (golfvorm)
    "breath_rate": False,    # Ademhalingsfrequentie /min
    "hr":          True,    # Hartslag (rPPG) /min
    "hr_ext":      True,    # Hartslag extern (vinger/horloge)
    "spo2_ext":    True,    # SpO2 extern
    "bp_sys":      False,    # Bloeddruk boven
    "bp_dia":      False,    # Bloeddruk onder
    "gsr":         True,    # Huidgeleiding extern (multimeter, uS)
}


def standaard_aan():
    """De metingen die bij het starten aan staan (volgens AAN_BIJ_START; een nieuwe meting staat standaard aan)."""
    return {k for k in METING if AAN_BIJ_START.get(k, True)}


VIDEO_KEYS = [m[0] for m in METINGEN if m[3] == "video"]
AUDIO_KEYS = [m[0] for m in METINGEN if m[3] == "audio" and m[0] not in ("rt", "resp_len")]
# Events die als losse "markering" met een teller worden opgeslagen (niet per frame):
EVENT_KEYS = ("blink", "gaze_chg", "shift")
# Extra audiokolommen (niet vergeleken, wel opgeslagen):
EXTRA_AUDIO = ["voiced", "speech"]
# Extra videokolommen (alleen opgeslagen): kwaliteit en de drie hartslag-methodes los:
VIDEO_EXTRA = ["breath_q", "hr_q", "hr_pos", "hr_chrom", "hr_green", "red_raw", "pupil_q"]

# ======================================================================
# 3. LANDMARK-NUMMERS (MediaPipe face mesh, 478 punten met refine_landmarks=True)
# ----------------------------------------------------------------------
# WAT/WAAROM/HOE: zie au_meter.py. "Rechts/links" = vanuit de PERSOON gezien.
#   Pose-punten (MediaPipe Pose): schouders 11/12, oren 7/8.
# ======================================================================

R_OUT, R_IN, R_UP, R_LOW, R_IRIS = 33, 133, 159, 145, 468
L_OUT, L_IN, L_UP, L_LOW, L_IRIS = 263, 362, 386, 374, 473
R_IRIS_RING, L_IRIS_RING = (469, 470, 471, 472), (474, 475, 476, 477)
R_BROW_IN, R_BROW_MID, R_BROW_OUT = 107, 105, 70
L_BROW_IN, L_BROW_MID, L_BROW_OUT = 336, 334, 300
LIP_TOP_OUT, LIP_TOP_IN, LIP_BOT_IN, LIP_BOT_OUT = 0, 13, 14, 17
MOUTH_R, MOUTH_L = 61, 291
NOSE_BASE, CHIN, FOREHEAD = 2, 152, 10
CHEEK_R, CHEEK_L = 234, 454
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365,
             379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93,
             234, 127, 162, 21, 54, 103, 67, 109]
POSE_IDX = (11, 12, 7, 8)    # linkerschouder, rechterschouder, linkeroor, rechteroor (beeldlinks/rechts)

# ======================================================================
# 4. HULPFUNCTIES + HOOFDHOEK + FEATURES
# ----------------------------------------------------------------------
# WAT:    Afstanden, hoofdhoek (yaw/pitch/roll) en ruwe gezichtsmetingen.
# WAAROM: Alles wordt gedeeld door 'iod' (afstand tussen de buitenste ooghoeken), zodat
#         de afstand tot de camera niet uitmaakt. d2 = 2D (voor verticale openingen, de
#         z van MediaPipe is ruisig), d3 = met diepte (voor brede maten).
# HOE:    Hoofdhoek: assenstelsel uit 4 punten (wang-wang, voorhoofd-kin), zie au_meter.py.
#         Positief = naar JE EIGEN linker / omhoog / linker schouder.
#         (TEKENS NOG LIVE CONTROLEREN: zie SIGN en STAPPENPLAN.md)
# ======================================================================

SIGN = {"yaw": +1, "pitch": +1, "roll": +1}


def d2(a, b):
    return float(math.hypot(a[0] - b[0], a[1] - b[1]))


def d3(a, b):
    return float(math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2))


def mid(a, b):
    return (a + b) / 2.0


def head_pose(P):
    # Een assenstelsel van het gezicht uit vier punten: ex = van wang naar wang (de 'zijwaartse' as),
    # ey = van voorhoofd naar kin (de 'omlaag' as), ez = loodrecht daarop (waar het gezicht naartoe kijkt).
    # Uit de richting van die assen volgen de drie hoeken.
    ex = P[CHEEK_L] - P[CHEEK_R]
    ey = P[CHIN] - P[FOREHEAD]
    ex = ex / np.linalg.norm(ex)
    # ey loodrecht op ex zetten (Gram-Schmidt), zodat de drie assen echt een rechthoekig stelsel vormen.
    ey = ey - np.dot(ey, ex) * ex
    ey = ey / np.linalg.norm(ey)
    ez = np.cross(ex, ey)
    # yaw = draaien naar links/rechts, pitch = knikken omhoog/omlaag, roll = scheef houden (schouder-oor).
    # SIGN draait het teken om als live blijkt dat een richting omgekeerd is.
    yaw = math.degrees(math.atan2(-ez[0], ez[2]))
    pitch = math.degrees(math.atan2(ez[1], math.hypot(ez[0], ez[2])))
    roll = math.degrees(math.atan2(ex[1], math.hypot(ex[0], ex[2])))
    return SIGN["yaw"] * yaw, SIGN["pitch"] * pitch, SIGN["roll"] * roll


def compute_features(P):
    """478 landmarks (pixels) -> ruwe getallen. Eenheid: oogafstand = 1 (hoeken: graden)."""
    iod = d3(P[R_OUT], P[L_OUT])
    f = {"iod": iod}
    # Wenkbrauwhoogte = wenkbrauwpunt -> bijbehorende ooghoek (die beweegt niet met het ooglid mee)
    b_in = (d2(P[R_BROW_IN], P[R_IN]) + d2(P[L_BROW_IN], P[L_IN])) / 2
    b_out = (d2(P[R_BROW_OUT], P[R_OUT]) + d2(P[L_BROW_OUT], P[L_OUT])) / 2
    b_mid = (d2(P[R_BROW_MID], mid(P[R_OUT], P[R_IN])) + d2(P[L_BROW_MID], mid(P[L_OUT], P[L_IN]))) / 2
    f["brow"] = (b_in + b_out + b_mid) / 3 / iod
    f["brow_gap"] = d3(P[R_BROW_IN], P[L_BROW_IN]) / iod       # fronsen = brauwen naar elkaar
    # Oogopening: ooglidopening / ooglengte
    f["ear_R"] = d2(P[R_UP], P[R_LOW]) / d3(P[R_OUT], P[R_IN])
    f["ear_L"] = d2(P[L_UP], P[L_LOW]) / d3(P[L_OUT], P[L_IN])
    f["ear"] = (f["ear_R"] + f["ear_L"]) / 2
    # Mond
    f["lip_gap"] = d2(P[LIP_TOP_IN], P[LIP_BOT_IN]) / iod
    f["lip_thick"] = (d2(P[LIP_TOP_OUT], P[LIP_TOP_IN]) + d2(P[LIP_BOT_IN], P[LIP_BOT_OUT])) / iod
    # Glimlach: liggen de mondhoeken HOGER dan het midden van de lippen? (langs de gezichts-"omlaag"-as)
    ey = P[CHIN][:2] - P[FOREHEAD][:2]
    ey = ey / np.linalg.norm(ey)
    lip_c = (P[LIP_TOP_IN][:2] + P[LIP_BOT_IN][:2]) / 2
    corners = (P[MOUTH_R][:2] + P[MOUTH_L][:2]) / 2
    f["lift"] = float(np.dot(lip_c - corners, ey)) / iod
    # Blik: horizontaal = iris tussen de ooghoeken (0 = buitenhoek, 1 = binnenhoek)
    def iris_pos(iris, outer, inner):
        v = inner[:2] - outer[:2]
        return float(np.dot(iris[:2] - outer[:2], v) / np.dot(v, v))
    t_r = iris_pos(P[R_IRIS], P[R_OUT], P[R_IN])
    t_l = iris_pos(P[L_IRIS], P[L_OUT], P[L_IN])
    f["gaze_h"] = ((t_r - 0.5) + (0.5 - t_l)) / 2             # positief = naar je eigen links
    # Blik verticaal: iris t.o.v. het midden van het ooglid, langs de gezichts-omlaag-as. Positief = omhoog.
    gv = []
    for iris, up, low, o, i in ((R_IRIS, R_UP, R_LOW, R_OUT, R_IN), (L_IRIS, L_UP, L_LOW, L_OUT, L_IN)):
        lid_mid = (P[up][:2] + P[low][:2]) / 2
        gv.append(float(np.dot(P[iris][:2] - lid_mid, ey)) / d2(P[o], P[i]))
    f["gaze_v"] = -(gv[0] + gv[1]) / 2
    f["yaw"], f["pitch"], f["roll"] = head_pose(P)
    return f


def pupil_ratio(gray, P):
    """EXPERIMENTEEL. Pupildiameter / irisdiameter uit het beeld zelf. -> (waarde, zekerheid 0-1); (None, 0) als niet te meten.
    HOE: kleine uitsnede rond elke iris, binnen een cirkel (80% van de iris, zonder ooglid/rand) het
    donkere deel (< midden tussen p5 en p95) = pupil.
    ZEKERHEID: hoe groter de iris in pixels en hoe groter het contrast pupil/iris, hoe zekerder. Bij donkere
    ogen of een kleine iris (camera ver weg / lage resolutie) is dat laag; de lijn wordt dan half doorzichtig getekend.
    Tip: een hogere resolutie (--res 1920x1080) maakt de iris groter en dus de meting betrouwbaarder."""
    h, w = gray.shape[:2]
    vals, qs = [], []
    for c_idx, ring in ((R_IRIS, R_IRIS_RING), (L_IRIS, L_IRIS_RING)):
        c = P[c_idx][:2]
        dia = (d2(P[ring[0]], P[ring[2]]) + d2(P[ring[1]], P[ring[3]])) / 2
        r = dia / 2
        if dia < PUPIL_MIN_IRIS_PX:
            continue
        x0, x1 = int(max(0, c[0] - r)), int(min(w, c[0] + r + 1))
        y0, y1 = int(max(0, c[1] - r)), int(min(h, c[1] + r + 1))
        roi = gray[y0:y1, x0:x1]
        if roi.shape[0] < 8 or roi.shape[1] < 8:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        mask = (xx - c[0]) ** 2 + (yy - c[1]) ** 2 <= (0.8 * r) ** 2
        px = roi[mask[:roi.shape[0], :roi.shape[1]]].astype(np.float32)
        if px.size < 30:
            continue
        lo, hi = np.percentile(px, [5, 95])
        if hi - lo < PUPIL_MIN_CONTRAST:
            continue
        frac = float(np.mean(px < (lo + hi) / 2))
        vals.append(0.8 * math.sqrt(min(frac, 0.95)))          # pupildiameter / irisdiameter
        qs.append(min(1.0, (hi - lo) / PUPIL_GOOD_CONTRAST) * min(1.0, dia / PUPIL_GOOD_IRIS_PX))
    if not vals:
        return None, 0.0
    q = float(np.mean(qs)) * (1.0 if len(vals) == 2 else 0.7)   # maar één oog bruikbaar = minder zeker
    return float(np.mean(vals)), q


# ======================================================================
# 5. DETECTORS: knipperen en blikverandering
# ----------------------------------------------------------------------
# WAT:    Zetten een continu signaal om in een gebeurtenis (event).
# WAAROM: Knipperen en een blikverandering zijn korte gebeurtenissen, geen niveaus.
# HOE:    Knipperen: "dicht" = oogopening < 55% van JOUW open-oog-waarde, weer "open" pas
#         boven 70% (hysterese). Gemeld als de ogen weer opengaan (dan is de duur bekend).
#         Blikverandering: blijft (max - min) van de horizontale blik in 0,4 s >= GAZE_JUMP,
#         dan is er gesprongen. Daarna 0,8 s pauze (anders tel je één beweging dubbel).
# ======================================================================

class BlinkDetector:
    def __init__(self):
        self.reset()

    def reset(self):
        self.cR = self.cL = False
        self.closed_since = None

    @staticmethod
    def _state(prev, ratio):
        if ratio < EYE_CLOSE_RATIO:
            return True
        if ratio > EYE_OPEN_RATIO:
            return False
        return prev

    def update(self, t, ratio_r, ratio_l):
        """Geeft de duur (s) van een net afgeronde knipper terug, anders None."""
        self.cR = self._state(self.cR, ratio_r)
        self.cL = self._state(self.cL, ratio_l)
        if self.cR and self.cL:
            if self.closed_since is None:
                self.closed_since = t
            return None
        if self.closed_since is not None:
            dur = t - self.closed_since
            self.closed_since = None
            if BLINK_MIN_S <= dur <= BLINK_MAX_S:
                return dur
        return None


class GazeChangeDetector:
    def __init__(self):
        self.buf = deque()
        self.last_t = -1e9

    def reset(self):
        self.buf.clear()

    def update(self, t, g):
        self.buf.append((t, g))
        while self.buf and t - self.buf[0][0] > GAZE_WINDOW_S:
            self.buf.popleft()
        vals = [v for _, v in self.buf]
        if max(vals) - min(vals) >= GAZE_JUMP and t - self.last_t >= GAZE_REFRACTORY_S:
            self.last_t = t
            return True
        return False


# ======================================================================
# 6. HANDEN: hand voor gezicht, handgebaren, friemelen
# ----------------------------------------------------------------------
# WAT:    - hand_face : ligt een hand (>= 2 handpunten) binnen de gezichtsrand?
#         - occluded_groups : welke meting-groepen worden écht bedekt (zie au_meter.py)
#         - HandMotion : handgebaren = snelheid van de POLS; friemelen = snelheid van de
#           VINGERTOPPEN t.o.v. de pols (de hand zelf beweegt dan weinig)
# WAAROM: Eén gebaar (arm beweegt) is iets anders dan friemelen (vingers spelen).
# HOE:    Snelheden per seconde, gedeeld door oogafstand (gebaren) of handgrootte
#         (friemelen), dan afgevlakt met een lopend gemiddelde. Geen hand in beeld = 0.
#         Let op: handtracking trilt een beetje; dat geeft een kleine "ruisvloer".
# ======================================================================

GROUP_LANDMARKS = {
    "brows": [R_BROW_IN, R_BROW_MID, R_BROW_OUT, L_BROW_IN, L_BROW_MID, L_BROW_OUT, R_IN, R_OUT, L_IN, L_OUT],
    "eyes":  [R_OUT, R_IN, R_UP, R_LOW, L_OUT, L_IN, L_UP, L_LOW],
    "gaze":  [R_OUT, R_IN, R_UP, R_LOW, R_IRIS, L_OUT, L_IN, L_UP, L_LOW, L_IRIS],
    "mouth": [LIP_TOP_OUT, LIP_TOP_IN, LIP_BOT_IN, LIP_BOT_OUT, NOSE_BASE, CHIN, MOUTH_R, MOUTH_L],
    "pose":  [CHEEK_R, CHEEK_L, FOREHEAD, CHIN],
}
GROUP_MIN_HITS = {"pose": 2}
HAND_BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
              (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]


def hand_in_face(P, hands_px):
    if P is None or not hands_px:
        return False
    oval = P[FACE_OVAL, :2].astype(np.float32).reshape(-1, 1, 2)
    n = 0
    for hand in hands_px:
        for (x, y) in hand:
            if cv2.pointPolygonTest(oval, (float(x), float(y)), False) >= 0:
                n += 1
    return n >= 2


def occluded_groups(P, hands_px):
    if P is None or not hands_px:
        return set()
    iod = d3(P[R_OUT], P[L_OUT])
    step = 0.05 * iod
    pts = []
    for hand in hands_px:
        for a, b in HAND_BONES:
            n = max(2, int(np.linalg.norm(hand[a] - hand[b]) / step) + 1)
            for s in np.linspace(0.0, 1.0, n):
                pts.append(hand[a] * (1 - s) + hand[b] * s)
    pts = np.array(pts)
    covered = set()
    for group, idxs in GROUP_LANDMARKS.items():
        lm = P[idxs, :2]
        dmin = np.min(np.linalg.norm(pts[:, None, :] - lm[None, :, :], axis=2), axis=0)
        if int(np.sum(dmin < OCCLUSION_RADIUS * iod)) >= GROUP_MIN_HITS.get(group, 1):
            covered.add(group)
    return covered


class HandMotion:
    TIPS = [4, 8, 12, 16, 20]

    def __init__(self):
        self.reset()

    def reset(self):
        self.prev, self.prev_t, self.mv, self.fd = None, None, 0.0, 0.0

    def update(self, t, hands, scale):
        """-> (handgebaar-snelheid in oogafstanden/s, vingersnelheid in handgroottes/s)"""
        if not hands or not scale:
            self.prev = None
            self.mv *= 0.8
            self.fd *= 0.8
            return self.mv, self.fd
        if self.prev is not None and t - self.prev_t > 0.005:
            dt = t - self.prev_t
            mv, fd = [], []
            for h in hands:
                j = int(np.argmin([np.linalg.norm(h[0] - p[0]) for p in self.prev]))
                p = self.prev[j]
                if np.linalg.norm(h[0] - p[0]) > 2.0 * scale:      # onwaarschijnlijke sprong (andere hand)
                    continue
                mv.append(np.linalg.norm(h[0] - p[0]) / dt / scale)
                sz, psz = np.linalg.norm(h[9] - h[0]), np.linalg.norm(p[9] - p[0])
                if sz < 5 or psz < 5:
                    continue
                rel, prel = (h[self.TIPS] - h[0]) / sz, (p[self.TIPS] - p[0]) / psz
                fd.append(float(np.mean(np.linalg.norm(rel - prel, axis=1))) / dt)
            if mv:
                self.mv += 0.3 * (max(mv) - self.mv)
            if fd:
                self.fd += 0.3 * (max(fd) - self.fd)
        self.prev, self.prev_t = [h.copy() for h in hands], t
        return self.mv, self.fd


# ======================================================================
# 7. SCHOUDERS: verzitten + ADEMHALING via de camera
# ----------------------------------------------------------------------
# WAT:    PostureAnalyzer: volgt de schouders (MediaPipe Pose) -> verzitten + ademgolf.
# WAAROM: Verzitten = lichaam verplaatst zich. Ademhaling = schouders/borst gaan
#         ~0,2-0,4x per seconde licht op en neer; dat kan een camera zien (zonder sensor).
# HOE:    Verzitten: verplaatsing van het schoudermidden in 1 s, gedeeld door de schouderbreedte
#         (>= SHIFT_DISP = event). Ademhaling: signaal = hoogte schouders MINUS hoogte oren
#         (zo valt beweging van het hele lichaam weg), gedeeld door schouderbreedte. Over 30 s:
#         bandfilter 0,1-0,7 Hz, dan de sterkste frequentie via FFT. Kwaliteit (0-1) = hoeveel
#         van het vermogen in de piek zit; onder BREATH_MIN_Q tonen we "--".
#         BEPERKING: werkt alleen goed als je stil zit en schouders + oren in beeld zijn; tijdens
#         praten of bewegen is het signaal rommelig. Verifieer met een telling (30 s zelf tellen).
# ======================================================================

class RespirationEstimator:
    def __init__(self):
        self.reset()

    def reset(self):
        self.buf = deque()
        self.rate, self.q, self.wave, self.last_calc = None, 0.0, 0.0, -1e9

    def add(self, t, v):
        self.buf.append((t, v))
        while self.buf and t - self.buf[0][0] > BREATH_WINDOW_S:
            self.buf.popleft()
        recent = [x for (tt, x) in self.buf if t - tt <= 8.0]
        self.wave += 0.4 * ((v - float(np.mean(recent))) - self.wave)      # hoogdoorlaat + afvlakken
        span = self.buf[-1][0] - self.buf[0][0]
        if span >= 15.0 and t - self.last_calc >= 2.0:
            self.last_calc = t
            self._estimate()

    def _estimate(self):
        arr = np.array(self.buf)
        fs = 10.0
        grid = np.arange(arr[0, 0], arr[-1, 0], 1.0 / fs)
        x = np.interp(grid, arr[:, 0], arr[:, 1])
        lo, hi = BREATH_BAND
        b, a = butter(2, [lo / (fs / 2), hi / (fs / 2)], btype="band")
        x = filtfilt(b, a, x - x.mean())
        X = np.abs(np.fft.rfft(x * np.hanning(len(x)), n=4096)) ** 2
        f = np.fft.rfftfreq(4096, 1.0 / fs)
        band = (f >= lo) & (f <= hi)
        peak = f[band][int(np.argmax(X[band]))]
        near = band & (np.abs(f - peak) <= 0.06)
        self.q = float(X[near].sum() / (X[band].sum() + 1e-12))
        self.rate = float(peak * 60.0)


class PostureAnalyzer:
    def __init__(self):
        self.resp = RespirationEstimator()
        self.reset()

    def reset(self):
        self.hist = deque()
        self.last_shift = -1e9
        self.resp.reset()

    def update(self, t, pose):
        """pose = array (4,3): x, y, zichtbaarheid van [schouder1, schouder2, oor1, oor2] of None.
        -> dict shift_v, shift (0/1), breath, breath_rate, breath_q (None = ongeldig)."""
        out = dict(shift_v=None, shift=None, breath=None, breath_rate=None, breath_q=None)
        if pose is None or pose[0, 2] < 0.5 or pose[1, 2] < 0.5:
            self.hist.clear()
            return out
        sw = float(np.linalg.norm(pose[0, :2] - pose[1, :2]))
        if sw < 20:
            return out
        m = (pose[0, :2] + pose[1, :2]) / 2
        self.hist.append((t, m))
        while self.hist and t - self.hist[0][0] > 1.0:
            self.hist.popleft()
        disp = float(np.linalg.norm(m - self.hist[0][1])) / sw
        out["shift_v"] = disp
        fired = disp >= SHIFT_DISP and t - self.last_shift >= SHIFT_REFRACTORY_S
        if fired:
            self.last_shift = t
        out["shift"] = 1.0 if fired else 0.0
        if pose[2, 2] >= 0.5 and pose[3, 2] >= 0.5:
            ear_y = (pose[2, 1] + pose[3, 1]) / 2
            self.resp.add(t, (m[1] - ear_y) / sw)
            out["breath"] = self.resp.wave
            out["breath_q"] = self.resp.q
            if self.resp.rate is not None and self.resp.q >= BREATH_MIN_Q:
                out["breath_rate"] = self.resp.rate
        return out


# ======================================================================
# 7b. HARTSLAG via de camera (rPPG)
# ----------------------------------------------------------------------
# WAT:    Schat je hartslag uit piepkleine kleurveranderingen van de huid (voorhoofd + wangen).
# WAAROM: Bij elke hartslag verandert het bloedvolume in de huid een fractie, zichtbaar in
#         het groen/rood van de camera (ca. 0,1-1% van de helderheid).
# HOE:    1. Elk frame: gemiddelde RGB van drie huidgebieden (voorhoofd, beide wangen; de
#            polygonen worden op het beeld getekend zodat je ze kunt controleren).
#         2. Elke seconde: de laatste 15 s op een vast ritme (30 Hz) zetten en met DRIE
#            methodes een polssignaal maken:  POS (Wang 2017), CHROM (de Haan 2013) en
#            alleen het groene kanaal.  Bandfilter 0,7-3 Hz (42-180 /min), dan de sterkste
#            frequentie via FFT.  Kwaliteit (0-1) = aandeel vermogen in de piek (+ harmonische).
#         3. hr = schatting van de methode met de hoogste kwaliteit, alleen als kwaliteit >= HR_MIN_Q.
#            De drie losse schattingen staan als hr_pos / hr_chrom / hr_green in video.csv.
#         4. Controles: frames met hand voor het gezicht, draaiend of snel bewegend hoofd tellen
#            niet mee. Achtergrondgebied: geeft een stuk achtergrond dezelfde frequentie als het
#            gezicht, dan is het licht-flikkering of camera-compressie en tonen we "--".
# BEPERKINGEN (eerlijk): nauwkeurigheid hooguit enkele slagen per minuut, alleen bij stil zitten en
#            goed, gelijkmatig licht. De hartslag verandert langzaam (15 s venster), dus verschillen
#            tussen vragen worden uitgesmeerd. Camera's met zware videocompressie (ook
#            Continuity Camera) maken het signaal slechter. Valideer met een horloge: typ het
#            getal in het veld "Referentie-bpm", dat wordt in markers.csv opgeslagen.
# ======================================================================

HR_WINDOW_S, HR_MIN_SPAN_S = 15.0, 8.0
HR_BAND = (0.7, 3.0)
HR_MIN_Q = 0.50
HR_MAX_HEAD_SPEED = 0.6       # oogafstanden per seconde; sneller bewegen = frame telt niet
FOREHEAD_LM = [109, 10, 338, 337, 151, 108]
CHEEK_R_LM = [121, 229, 50, 209]
CHEEK_L_LM = [449, 350, 429, 280]


def roi_polygons(P):
    """Drie huidgebieden als polygonen (pixels), iets verkleind zodat haar/randen wegvallen."""
    hull = cv2.convexHull(P[FOREHEAD_LM, :2].astype(np.float32)).reshape(-1, 2)
    polys = [hull, P[CHEEK_R_LM, :2], P[CHEEK_L_LM, :2]]
    out = []
    for poly, k in zip(polys, (0.80, 0.85, 0.85)):
        c = poly.mean(axis=0)
        out.append(c + (poly - c) * k)
    return out


def poly_mean_rgb(frame, poly):
    h, w = frame.shape[:2]
    pts = np.round(poly).astype(np.int32)
    x0, y0 = np.maximum(pts.min(axis=0), 0)
    x1, y1 = min(w, int(pts[:, 0].max()) + 1), min(h, int(pts[:, 1].max()) + 1)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(mask, [(pts - np.array([x0, y0])).astype(np.int32)], 255)
    if cv2.countNonZero(mask) < 30:
        return None
    b, g, r, _ = cv2.mean(frame[y0:y1, x0:x1], mask)
    return np.array([r, g, b])


def lab_a(rgb):
    """a*-waarde (CIELAB) van een gemiddelde RGB-kleur (0-255). Hoger = roder, lager = groener. Staat los van helderheid."""
    px = np.array([[np.clip(np.asarray(rgb, dtype=np.float32) / 255.0, 0.0, 1.0)]], dtype=np.float32)
    return float(cv2.cvtColor(px, cv2.COLOR_RGB2LAB)[0, 0, 1])


def bg_patch(frame, P):
    """Gemiddelde RGB van een stukje achtergrond naast het gezicht (controle op licht-artefacten)."""
    h, w = frame.shape[:2]
    iod = d3(P[R_OUT], P[L_OUT])
    s = int(0.7 * iod)
    cx, cy = float(P[:, 0].mean()), float(P[NOSE_BASE][1])
    for dx in (-2.4 * iod, 2.4 * iod):
        x0, y0 = int(cx + dx - s / 2), int(cy - s / 2)
        if s >= 8 and x0 >= 0 and y0 >= 0 and x0 + s <= w and y0 + s <= h:
            b, g, r, _ = cv2.mean(frame[y0:y0 + s, x0:x0 + s])
            return np.array([r, g, b])
    return None


class RppgEstimator:
    FS = 30.0

    def __init__(self):
        self.reset()

    def reset(self):
        self.buf, self.last_calc, self.last_t = deque(), -1e9, None
        self.out = dict(hr=None, q=0.0, pos=None, chrom=None, green=None, artefact=False)

    def add(self, t, rgb, bg, ok):
        if not ok or rgb is None:
            if self.last_t is not None and t - self.last_t > 2.0:
                self.out = dict(hr=None, q=0.0, pos=None, chrom=None, green=None, artefact=False)
            return self.out
        if self.last_t is not None and t - self.last_t > 1.0:      # lang gat: opnieuw beginnen
            self.buf.clear()
        self.last_t = t
        self.buf.append((t, rgb[0], rgb[1], rgb[2], *(bg if bg is not None else (np.nan,) * 3)))
        while self.buf and t - self.buf[0][0] > HR_WINDOW_S:
            self.buf.popleft()
        if self.buf[-1][0] - self.buf[0][0] >= HR_MIN_SPAN_S and t - self.last_calc >= 1.0:
            self.last_calc = t
            self._estimate()
        return self.out

    @staticmethod
    def _pos(cn, fs):
        n, L = len(cn), int(1.6 * fs)
        h = np.zeros(n)
        for i in range(L, n + 1):
            w = cn[i - L:i].T
            w = w / w.mean(axis=1, keepdims=True)
            s1, s2 = w[1] - w[2], -2 * w[0] + w[1] + w[2]
            p = s1 + (s1.std() / (s2.std() + 1e-9)) * s2
            h[i - L:i] += p - p.mean()
        return h

    def _signals(self, arr):
        cn = arr / arr.mean(axis=0)
        R, G, B = cn[:, 0], cn[:, 1], cn[:, 2]
        xs, ys = 3 * R - 2 * G, 1.5 * R + G - 1.5 * B
        return dict(pos=self._pos(cn, self.FS), chrom=xs - (xs.std() / (ys.std() + 1e-9)) * ys, green=G - 1.0)

    def _peak(self, x):
        lo, hi = HR_BAND
        b, a = butter(3, [lo / (self.FS / 2), hi / (self.FS / 2)], btype="band")
        x = filtfilt(b, a, x - x.mean())
        X = np.abs(np.fft.rfft(x * np.hanning(len(x)), n=8192)) ** 2
        f = np.fft.rfftfreq(8192, 1.0 / self.FS)
        band = (f >= lo) & (f <= hi)
        fp = f[band][int(np.argmax(X[band]))]
        near = np.abs(f - fp) <= 0.13
        if 2 * fp <= hi:
            near |= np.abs(f - 2 * fp) <= 0.13
        return float(fp * 60.0), float(X[near & band].sum() / (X[band].sum() + 1e-12))

    def _estimate(self):
        arr = np.array(self.buf)
        grid = np.arange(arr[0, 0], arr[-1, 0], 1.0 / self.FS)
        rgb = np.stack([np.interp(grid, arr[:, 0], arr[:, c]) for c in (1, 2, 3)], axis=1)
        est = {k: self._peak(v) for k, v in self._signals(rgb).items()}
        best = max(est, key=lambda k: est[k][1])
        hr, q = est[best]
        art = False
        if not np.isnan(arr[:, 4:7]).any():                         # achtergrond-controle
            bgv = np.stack([np.interp(grid, arr[:, 0], arr[:, c]) for c in (4, 5, 6)], axis=1)
            bhr, bq = self._peak(self._signals(bgv)["green"])     # groen: flikkering over alle kleuren zou bij POS wegvallen
            art = abs(bhr - hr) < 3.0 and bq >= 0.6 * q
        good = q >= HR_MIN_Q and not art
        self.out = dict(hr=hr if good else None, q=q, artefact=art,
                        pos=est["pos"][0], chrom=est["chrom"][0], green=est["green"][0])


# ======================================================================
# 8. DE VIDEO-ANALYZER (alle videometingen per frame)
# ----------------------------------------------------------------------
# WAT:    Krijgt per frame de landmarks (gezicht, handen, schouders) + het grijze beeld
#         en geeft een dict {meting: waarde of None} terug, volgens het METINGEN-register.
# WAAROM: Eén plek waar de metingen ontstaan; None = "niet te meten" (hand ervoor, hoofd
#         te ver gedraaid, ...). We loggen dan NIETS (geen gokwaarde).
# HOE:    1. KALIBRATIE (calib_seconds, neutraal kijken, niet praten): mediaan van de
#            ruwe features = jouw "neutraal". Daarna meten we verschillen daarmee
#            (hoofdhoeken, blik, wenkbrauwen, lippen, glimlach) en gebruiken we de
#            open-oog-waarde voor knipperen.
#         2. Geldigheid per groep (brows/eyes/gaze/mouth/pose): hand ervoor of hoofd te ver
#            gedraaid -> die groep geeft None.
#         3. Events (blink, gaze_chg, shift) staan per frame als 0/1.
# ======================================================================

BASE_KEYS = ["ear_R", "ear_L", "ear", "brow", "brow_gap", "lip_thick", "lift",
             "gaze_h", "gaze_v", "yaw", "pitch", "roll"]


class VideoAnalyzer:
    def __init__(self, calib_seconds=CALIB_SECONDS):
        self.calib_seconds = calib_seconds
        self.blink, self.gaze_det = BlinkDetector(), GazeChangeDetector()
        self.hand, self.posture, self.rppg = HandMotion(), PostureAnalyzer(), RppgEstimator()
        self.red_ema = None
        # Begin meteen met kalibreren: de eerste seconden zijn de "neutrale" uitgangssituatie van de testpersoon.
        # (None = de starttijd wordt pas bij het eerste frame gezet, in update().)
        self.start_calibration(None)

    def start_calibration(self, t):
        # Alles terug naar nul. Wordt ook aangeroepen als je op K drukt (opnieuw kalibreren).
        self.calibrating, self.calib_t0, self.calib_feats = True, t, []
        self.base = {}
        self.vals, self.valid, self.face = {}, {}, False
        self.fid_since, self.fid_on, self.last_iod = None, False, None
        self.prev_nose, self.rois = None, []
        self.rppg.reset()
        self.pose_out = self.posture.update(0, None)
        for d in (self.blink, self.gaze_det, self.hand, self.posture):
            d.reset()

    def calib_progress(self, t):
        if self.calib_t0 is None:
            return 0.0
        return min(1.0, (t - self.calib_t0) / self.calib_seconds)

    def _finish_calibration(self):
        # Baseline = de MEDIAAN van alle kalibratieframes per kenmerk. De mediaan is robuust tegen
        # uitschieters (bijv. één keer knipperen of even wegkijken).
        for k in BASE_KEYS:
            self.base[k] = float(np.median([f[k] for f in self.calib_feats]))
        self.calibrating = False

    def update(self, t, P, hands_px, pose, pose_ran, gray, frame=None):
        """P: (478,3) pixels of None. pose: (4,3) of None. pose_ran: is Pose dit frame uitgevoerd?"""
        # Eerste frame: nu pas weten we de tijd, dus nu start de kalibratieklok.
        if self.calib_t0 is None:
            self.calib_t0 = t
        # v = de uitkomst van DIT frame. Alles begint als None ("geen meting"); alleen wat betrouwbaar
        # gemeten kan worden wordt ingevuld. None komt in de CSV als lege cel en in de grafiek als onderbreking.
        v = {k: None for k in VIDEO_KEYS}
        for k in VIDEO_EXTRA:
            v[k] = None
        self.vals = v
        self.face = P is not None

        # handen (ook zonder gezicht): gebaren + friemelen
        # Handbewegingen worden genormaliseerd met de afstand tussen de ogen (iod), zodat ze niet afhangen
        # van hoe dicht je bij de camera zit. Zonder gezicht gebruiken we de laatst bekende waarde.
        scale = self.last_iod
        if P is not None:
            f = compute_features(P)
            self.last_iod = scale = f["iod"]
        mv, fd = self.hand.update(t, hands_px, scale)
        v["hand_move"], v["fidget"] = mv, fd
        # Friemelen aan/uit met hysterese: pas AAN na FIDGET_MIN_S aaneengesloten onrust boven FIDGET_ON,
        # pas UIT als de onrust onder de lagere drempel FIDGET_OFF komt. Zo flikkert de status niet.
        if fd >= FIDGET_ON:
            self.fid_since = self.fid_since if self.fid_since is not None else t
            if t - self.fid_since >= FIDGET_MIN_S:
                self.fid_on = True
        elif fd <= FIDGET_OFF:
            self.fid_since, self.fid_on = None, False
        v["fidget_on"] = 1.0 if self.fid_on else 0.0

        # schouders: verzitten + ademhaling (Pose draait niet elk frame: houd de laatste waarde vast)
        if pose_ran:
            self.pose_out = self.posture.update(t, pose)
        # Pose draait niet elk frame (zwaar). Tussendoor gebruiken we de laatste uitkomst, behalve 'shift'
        # (een gebeurtenis): die is tussendoor 0, anders zou één verzitting meerdere keren tellen.
        po = self.pose_out
        for k in ("shift_v", "breath", "breath_rate", "breath_q"):
            v[k] = po[k]
        v["shift"] = po["shift"] if pose_ran else (0.0 if po["shift"] is not None else None)

        # Geen gezicht gevonden: rPPG en rood-meting krijgen "geen data", blink/blik-detectors starten opnieuw
        # (anders zouden ze na het terugkomen een vals event geven) en alle gezichtsgroepen zijn ongeldig.
        if P is None:
            self.rppg.add(t, None, None, False)
            self.red_ema = None
            self.prev_nose, self.rois = None, []
            self.blink.reset()
            self.gaze_det.reset()
            self.valid = {g: False for g in GROUP_LANDMARKS}
            return v

        # covered = welke gezichtsgroepen (wenkbrauwen, ogen, mond...) nu door een hand bedekt worden.
        # Die groepen worden niet gemeten, want de landmarks zijn dan onbetrouwbaar.
        covered = occluded_groups(P, hands_px)
        v["hand_face"] = 1.0 if hand_in_face(P, hands_px) else 0.0

        # --- hartslag (rPPG): huidgebieden, bewegingscontrole, schatting ---
        # Hoofdsnelheid (in oogafstanden per seconde): bij snelle bewegingen is de huidkleur onbetrouwbaar
        # voor hartslag en rood-meting, dus die frames worden overgeslagen.
        nose = P[NOSE_BASE][:2]
        speed = 0.0
        if self.prev_nose is not None and t > self.prev_nose[0]:
            speed = float(np.linalg.norm(nose - self.prev_nose[1])) / f["iod"] / (t - self.prev_nose[0])
        self.prev_nose = (t, nose)
        # rgb = gemiddelde huidkleur (voorhoofd + wangen), bg = kleur van een stukje achtergrond ernaast.
        rgb = bg = None
        self.rois = roi_polygons(P)
        if frame is not None:
            means = [m for m in (poly_mean_rgb(frame, p) for p in self.rois) if m is not None]
            rgb = np.mean(means, axis=0) if means else None
            bg = bg_patch(frame, P)
        # ok = mag dit frame meegeteld worden voor hartslag/rood? Alleen bij: geen hand voor het gezicht,
        # rustig hoofd en gezicht redelijk naar de camera gericht.
        ok = (v["hand_face"] == 0.0 and speed < HR_MAX_HEAD_SPEED
              and abs(f["yaw"]) < MAX_YAW and abs(f["pitch"]) < MAX_PITCH)
        o = self.rppg.add(t, rgb, bg, ok)
        v["hr"], v["hr_q"] = o["hr"], o["q"]
        v["hr_pos"], v["hr_chrom"], v["hr_green"] = o["pos"], o["chrom"], o["green"]

        # --- gezichtsrood: a* (rood-groen) van de huidgebieden min a* van de achtergrond (vangt witbalans/licht af) ---
        if rgb is not None and ok:
            a_face = lab_a(rgb)
            v["red_raw"] = a_face
            if bg is not None:
                r = a_face - lab_a(bg)
                self.red_ema = r if self.red_ema is None else self.red_ema + 0.3 * (r - self.red_ema)
                v["redness"] = self.red_ema
        else:
            self.red_ema = None

        # --- kalibreren ---
        # Tijdens kalibratie wordt alleen verzameld (geen metingen). Frames met een hand voor het gezicht
        # of een weggedraaid hoofd tellen niet mee. Klaar na calib_seconds ÉN genoeg bruikbare frames.
        if self.calibrating:
            ok = not covered and abs(f["yaw"]) < MAX_YAW and abs(f["pitch"]) < MAX_PITCH
            self.valid = {g: ok for g in GROUP_LANDMARKS}
            if ok:
                self.calib_feats.append(f)
            if (t - self.calib_t0) >= self.calib_seconds and len(self.calib_feats) >= MIN_CALIB_FRAMES:
                self._finish_calibration()
            return v

        # --- meten ---
        # Vanaf hier: meten ten opzichte van de baseline (b). Alle waarden hieronder zijn dus
        # "verschil met neutraal", behalve 'ear' (oogopening) die absoluut blijft voor knipperdetectie.
        b = self.base
        yaw_r, pitch_r, roll_r = f["yaw"] - b["yaw"], f["pitch"] - b["pitch"], f["roll"] - b["roll"]
        # turned = hoofd te ver gedraaid t.o.v. neutraal: dan zijn oog/wenkbrauw/mond-metingen vertekend.
        turned = abs(yaw_r) > MAX_YAW or abs(pitch_r) > MAX_PITCH or abs(roll_r) > MAX_ROLL
        rR, rL = f["ear_R"] / b["ear_R"], f["ear_L"] / b["ear_L"]
        # Ogen 'open' = beide ogen groter dan een deel van hun baseline. Blikrichting meten we alleen met open ogen.
        eyes_open = rR > EYE_OPEN_RATIO and rL > EYE_OPEN_RATIO
        # g = per groep: mag deze groep nu gemeten worden? (hoofd recht genoeg én niet door een hand bedekt)
        g = {x: (not turned) and (x not in covered) for x in ("brows", "eyes", "mouth")}
        g["pose"] = "pose" not in covered
        g["gaze"] = g["eyes"] and abs(yaw_r) < MAX_YAW_GAZE and eyes_open and "gaze" not in covered
        # Bewaar de geldigheid: de tekening in het beeld kleurt groepen die niet gemeten worden grijs/rood.
        self.valid = g

        if g["pose"]:
            v["yaw"], v["pitch"], v["roll"] = yaw_r, pitch_r, roll_r
            v["head_off"] = math.hypot(yaw_r, pitch_r)
        if g["eyes"]:
            v["ear"] = f["ear"]
            # Knipperdetector (met hysterese): geeft de duur van een knipper terug op het moment dat het oog weer open gaat.
            dur = self.blink.update(t, rR, rL)
            v["blink"] = 1.0 if dur is not None else 0.0
        else:
            self.blink.reset()
        if g["gaze"]:
            v["gaze_h"] = f["gaze_h"] - b["gaze_h"]
            v["gaze_v"] = f["gaze_v"] - b["gaze_v"]
            # Pupil/iris-verhouding: experimenteel, werkt slecht bij donkere ogen (dan None).
            pr, pq = pupil_ratio(gray, P) if gray is not None else (None, 0.0)
            v["pupil"] = pr if (pr is not None and pq >= PUPIL_MIN_Q) else None
            v["pupil_q"] = pq            # zekerheid: de grafiek tekent onzekere stukken half doorzichtig
            v["gaze_chg"] = 1.0 if self.gaze_det.update(t, f["gaze_h"]) else 0.0
        else:
            self.gaze_det.reset()
        if g["brows"]:
            v["brow"] = f["brow"] - b["brow"]
            # Fronsen = de afstand tussen de wenkbrauwen wordt KLEINER dan neutraal (daarom baseline min nu).
            v["frown"] = b["brow_gap"] - f["brow_gap"]
        if g["mouth"]:
            v["smile"] = f["lift"] - b["lift"]
            # Lipcompressie meten we alleen bij gesloten mond (anders meet je gewoon praten).
            if f["lip_gap"] < LIP_CLOSED_MAX:
                v["lipc"] = b["lip_thick"] - f["lip_thick"]
        return v


# ======================================================================
# 9. DE AUDIO-ANALYZER (stemmetingen per 20 ms)
# ----------------------------------------------------------------------
# WAT:    Krijgt microfoonblokjes en geeft elke 20 ms een dict met: volume (db),
#         toonhoogte (f0), stemspanning (alpha), stemhelderheid (hnr), stemtrilling
#         (jitter, shimmer), spreeksnelheid (rate) en spraak-ja/nee (speech).
# WAAROM: Stem is in de literatuur een sterkere cue dan gezichtsbewegingen.
# HOE:    Per frame (venster ~43 ms, Hann):
#         * volume   : RMS in dBFS.
#         * f0       : autocorrelatie (zoals spectogram.py), kleinste piek >= 90% van de
#                      hoogste (voorkomt octaaffouten), met parabool-interpolatie.
#         * hnr      : uit de autocorrelatiepiek r:  10*log10(r/(1-r))  (bij Praat: precies zo).
#         * alpha    : energie 1-5 kHz t.o.v. 50 Hz-1 kHz in dB. Hoger = "scherper/gespannen" stem.
#         * spraak   : volume > ruisvloer + 12 dB (ruisvloer = 10e percentiel van de laatste 20 s),
#                      met 0,4 s nahang en minimaal 0,12 s.
#         * rate     : pieken in het volumeverloop (= lettergrepen) per seconde spraaktijd.
#         * jitter/shimmer/HNR: alleen met Parselmouth (Praat). Zonder blijven die "--":
#                      met alleen autocorrelatie is jitter niet nauwkeurig genoeg te meten.
#         Waarden die alleen bij spraak/stem bestaan, zijn anders None (anders vervuilt stilte
#         het gemiddelde).
# LET OP: de microfoon hoort ook de AFNEMER. Daarom is de Spatie-knop (beurt) nodig:
#         alleen het antwoordvenster van de testpersoon telt mee.
# ======================================================================

SPEC_COLS = int(5.0 / AUDIO_HOP_S)     # 5 s spectrogram
SPEC_FMAX = 17000                      # bovengrens spectrogram in Hz (nooit meer dan de helft van de samplefrequentie)


class AudioAnalyzer:
    def __init__(self, fs, use_praat=True):
        self.fs = fs
        # Analysevenster: 2048 samples (~43 ms bij 48 kHz) is lang genoeg voor f0 vanaf 70 Hz (twee perioden).
        self.win = 2048 if fs <= 48000 else 4096
        # Er komt elke AUDIO_HOP_S (20 ms) een nieuw resultaat; de vensters overlappen dus.
        self.hop = int(round(fs * AUDIO_HOP_S))
        self.hann = np.hanning(self.win).astype(np.float32)
        fr = np.fft.rfftfreq(self.win, 1.0 / fs)
        # Frequentiemaskers voor de alpha-ratio: laag 50 Hz-1 kHz tegenover hoog 1-5 kHz.
        self.m_low = (fr >= 50) & (fr < 1000)
        self.m_high = (fr >= 1000) & (fr < 5000)
        # Spectrogram: hoeveel FFT-bins tot SPEC_FMAX, gegroepeerd tot ~96 rijen zodat het beeld licht blijft.
        nb = min(int(SPEC_FMAX / (fs / self.win)), self.win // 2)
        self.grp = max(1, nb // 96)
        self.rows = nb // self.grp
        self.nb = self.rows * self.grp
        self.fmax_khz = self.nb * (fs / self.win) / 1000.0     # echte bovengrens van het beeld
        # Pre-emphasis (versterkt hoge tonen) alleen voor de weergave, zodat ook zwakke hoge frequenties zichtbaar zijn.
        self.pre = np.abs(1 - 0.97 * np.exp(-2j * np.pi * fr[:self.nb] / fs))   # pre-emphasis alleen voor beeld
        self.spec = np.full((self.rows, SPEC_COLS), -100.0, np.float32)
        self.spec_lock = threading.Lock()
        self.use_praat = use_praat and parselmouth is not None
        self.reset()

    def reset(self):
        # buf = ruwe samples die nog niet zijn verwerkt; buf0 = sampleteller van buf[0]; next_end = waar het volgende
        # analysevenster eindigt. Zo kan elk binnenkomend blokje (1024 samples) in vensters van 2048 worden verdeeld.
        self.buf, self.buf0, self.next_end, self.n_total = np.zeros(0, np.float32), 0, self.win, 0
        self.t_start = None
        # Ruisvloer: het 10e percentiel van het volume van de laatste 20 s (= de stille momenten).
        self.db_hist, self.floor, self.n_frames = deque(maxlen=int(20 / AUDIO_HOP_S)), -60.0, 0
        self.loud_since, self.last_loud = None, -1e9
        self.env = deque(maxlen=int(4.0 / AUDIO_HOP_S))
        self.rate, self.praat = None, dict(t=-1e9, jitter=None, shimmer=None, hnr=None)
        self.voiced_hist = deque(maxlen=40)

    def get_spec(self):
        with self.spec_lock:
            return self.spec.copy()

    # ---- hoofdingang: een blokje samples erin, lijst (t, vals) eruit -------------------
    def process(self, t_cb, x):
        self.n_total += len(x)
        # Tijdstempels: we weten alleen wanneer een blokje BINNENKWAM (t_cb). Daaruit rekenen we terug naar het
        # moment van sample 0. De geluidskaart-klok loopt iets anders dan die van de computer; t_start wordt
        # daarom langzaam bijgesteld, zodat de audio- en videotijden bij elkaar blijven passen.
        cand = t_cb - self.n_total / self.fs                 # tijd van sample 0 (de klok van de
        if self.t_start is None or cand < self.t_start:      # geluidskaart loopt iets anders dan die
            self.t_start = cand                              # van de computer: bijstellen)
        else:
            self.t_start += 0.001 * (cand - self.t_start)
        self.buf = np.concatenate([self.buf, x.astype(np.float32)])
        out = []
        # Zolang er genoeg samples zijn voor een volledig venster: analyseer het en schuif 20 ms op.
        while self.next_end <= self.buf0 + len(self.buf):
            e = self.next_end - self.buf0
            t = self.t_start + (self.next_end - self.win / 2) / self.fs
            out.append((t, self._frame(t, self.buf[e - self.win:e])))
            self.next_end += self.hop
        # Houd maar 1,2 s samples bij (voor Praat en het venster); de rest weg om geheugen te sparen.
        keep = int(1.2 * self.fs)
        if len(self.buf) > keep:
            drop = len(self.buf) - keep
            self.buf, self.buf0 = self.buf[drop:], self.buf0 + drop
        return out

    # ---- één frame -----------------------------------------------------------------------
    def _frame(self, t, w):
        fs, n = self.fs, self.win
        # Gelijkspanning eraf, anders vervuilt dat het volume en de autocorrelatie.
        x = w - w.mean()
        db = 20 * math.log10(float(np.sqrt(np.mean(x * x))) + 1e-9)
        self.db_hist.append(db)
        self.n_frames += 1
        # Elke 25 frames (0,5 s) de ruisvloer opnieuw berekenen.
        if self.n_frames % 25 == 0 and len(self.db_hist) > 50:
            self.floor = float(np.percentile(self.db_hist, 10))

        # spraak-detectie
        # Spraakdetectie: luider dan de ruisvloer + marge. 'speech' vraagt bovendien een minimale duur en heeft nahang
        # (SPEECH_HANG_S), zodat korte stiltes tussen woorden de zin niet knippen.
        loud = db > self.floor + SPEECH_MARGIN_DB
        if loud:
            if self.loud_since is None:
                self.loud_since = t
            self.last_loud = t
        elif self.loud_since is not None and t - self.last_loud > SPEECH_HANG_S:
            self.loud_since = None
        speech = (self.loud_since is not None and t - self.loud_since >= SPEECH_MIN_S
                  and t - self.last_loud <= SPEECH_HANG_S)

        # toonhoogte via autocorrelatie
        # Autocorrelatie via FFT (Wiener-Chinchin): rfft -> |.|^2 -> irfft. Een toon met periode T geeft een piek
        # bij lag T; f0 = samplefrequentie / lag. Genormeerd op lag 0, dus pieken liggen tussen -1 en 1.
        spec2 = np.fft.rfft(x, 2 * n)
        ac = np.fft.irfft(np.abs(spec2) ** 2)[:n]
        ac = ac / (ac[0] + 1e-12)
        # Zoek alleen pieken in het lag-bereik dat bij F0_MAX..F0_MIN hoort.
        lo, hi = int(fs / F0_MAX), int(fs / F0_MIN)
        seg = ac[lo - 1:hi + 2]
        f0 = r = None
        k = np.where((seg[1:-1] > seg[:-2]) & (seg[1:-1] >= seg[2:]))[0] + 1
        if len(k):
            mx = seg[k].max()
            # Neem de KLEINSTE lag met een piek van minstens 90% van de hoogste: voorkomt octaaffouten (halve f0).
            k0 = int(k[seg[k] >= mx - 0.1 * abs(mx)][0])
            r = float(seg[k0])
            y0, y1, y2 = seg[k0 - 1], seg[k0], seg[k0 + 1]
            den = y0 - 2 * y1 + y2
            # Parabool door drie punten rond de piek: geeft lag met sub-sample nauwkeurigheid (fijnere f0).
            lag = (lo - 1) + k0 + (0.5 * (y0 - y2) / den if den != 0 else 0.0)
            f0 = fs / lag
        # 'Stemhebbend' = duidelijk periodiek (r hoog) EN hoorbaar boven de ruis. Alleen dan tellen f0/alpha/hnr mee.
        voiced = bool(r is not None and r >= F0_VOICED_R and db > self.floor + 6.0 and (speech or loud))
        self.voiced_hist.append(voiced)

        # spectrum (alpha-ratio + spectrogram)
        # Spectrum met Hann-venster: voor de alpha-ratio en voor één kolom van het spectrogram.
        X = np.abs(np.fft.rfft(x * self.hann))
        alpha = None
        if voiced:
            pw = X ** 2
            alpha = 10 * math.log10((pw[self.m_high].sum() + 1e-12) / (pw[self.m_low].sum() + 1e-12))
        col = 20 * np.log10(X[:self.nb] * self.pre / (n / 4) + 1e-10)
        col = col.reshape(self.rows, self.grp).mean(axis=1)
        with self.spec_lock:
            # Spectrogram scrolt: alles één kolom naar links, nieuwste kolom rechts.
            self.spec = np.roll(self.spec, -1, axis=1)
            self.spec[:, -1] = col

        # Praat-metingen (jitter, shimmer, HNR) elke 0,25 s tijdens stem
        # Praat (jitter/shimmer/HNR) is zwaar: maar elke ~0,25 s en alleen na genoeg aaneengesloten stemhebbende frames.
        if self.use_praat and voiced and self.n_frames % 12 == 0 and sum(self.voiced_hist) >= 20:
            self._praat(t)
        fresh = (t - self.praat["t"]) < 0.6

        # spreeksnelheid
        self.env.append((db, loud, voiced))
        if self.n_frames % 25 == 0:
            self._update_rate(speech)

        hnr = None
        # HNR uit de autocorrelatiepiek (zoals Praat): 10*log10(r/(1-r)). Praat's eigen waarde gaat voor als die vers is.
        if voiced and r is not None and r < 1.0:
            hnr = float(np.clip(10 * math.log10(r / (1 - r + 1e-6)), -5, 40))
        if fresh and self.praat["hnr"] is not None and voiced:
            hnr = self.praat["hnr"]
        return dict(
            # Waarden buiten spraak zijn None, zodat stilte het gemiddelde van het antwoord niet vervuilt.
            db=db if speech else None,
            f0=float(f0) if voiced else None,
            alpha=alpha, hnr=hnr,
            jitter=self.praat["jitter"] if (fresh and voiced) else None,
            shimmer=self.praat["shimmer"] if (fresh and voiced) else None,
            rate=self.rate if speech else None,
            voiced=1.0 if voiced else 0.0, speech=1.0 if speech else 0.0, db_raw=db,
            speech_t0=self.loud_since, speech_last=self.last_loud)

    def _update_rate(self, speech):
        if not speech:
            self.rate = None
            return
        arr = np.array(self.env, dtype=float)
        dur = float(arr[:, 1].sum()) * AUDIO_HOP_S
        if dur < 1.0:
            self.rate = None
            return
        # Lettergrepen tellen: volumeverloop licht gladstrijken en pieken zoeken (elke klinker is een piek).
        # Delen door de echte spraaktijd geeft lettergrepen per seconde.
        d = np.convolve(arr[:, 0], np.ones(3) / 3, mode="same")
        pk, _ = find_peaks(d, prominence=3.0, distance=max(1, int(0.1 / AUDIO_HOP_S)))
        pk = [p for p in pk if arr[p, 1] > 0 and arr[p, 2] > 0]
        self.rate = len(pk) / dur

    def _praat(self, t):
        try:
            x = self.buf[-int(0.8 * self.fs):].astype(np.float64)
            snd = parselmouth.Sound(x, sampling_frequency=self.fs)
            pp = praat_call(snd, "To PointProcess (periodic, cc)", F0_MIN, F0_MAX)
            jit = praat_call(pp, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3) * 100
            shim = praat_call([snd, pp], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6) * 100
            hn = praat_call(praat_call(snd, "To Harmonicity (cc)", 0.01, F0_MIN, 0.1, 1.0), "Get mean", 0, 0)
            ok = lambda v: None if (v is None or not np.isfinite(v)) else float(v)
            self.praat = dict(t=t, jitter=ok(jit), shimmer=ok(shim), hnr=ok(hn))
        except Exception:
            self.praat = dict(t=t, jitter=None, shimmer=None, hnr=None)


# ======================================================================
# 10. MICROFOON-WORKER
# ----------------------------------------------------------------------
# WAT:    Opent de microfoon (sounddevice), draait de AudioAnalyzer in een eigen thread
#         en stuurt elk frame naar de Session. Kan ook een WAV-bestand schrijven.
# WAAROM: De audio-callback moet razendsnel zijn (anders hoor je krakjes); het rekenwerk
#         gebeurt daarom in een aparte thread, via een wachtrij.
# HOE:    De stream wordt in de HOOFDTHREAD gestart (macOS vraagt daar om microfoontoegang).
#         De WAV begint op het moment dat je opname aanzet; dat tijdstip komt in markers.csv.
# ======================================================================

class MicWorker:
    def __init__(self, session, device=None, use_praat=True):
        # Begrensde wachtrij (~12 s audio): loopt de analyse achter, dan groeit het geheugen niet eindeloos en
        # loopt het geluid niet steeds verder achter. Overgeslagen blokken worden geteld en in de status getoond.
        self.session, self.q, self.running = session, queue.Queue(maxsize=MIC_QUEUE_MAX), False
        self.status, self.dropped = "", 0
        info = sd.query_devices(device if device is not None else sd.default.device[0], "input")
        self.fs, self.name = int(info["default_samplerate"]), info["name"]
        self.an = AudioAnalyzer(self.fs, use_praat)
        self.latest = {}
        self.wav, self.wav_lock = None, threading.Lock()
        self.stream = sd.InputStream(device=device, samplerate=self.fs, channels=1, dtype="float32",
                                     blocksize=1024, callback=self._cb)

    def _cb(self, indata, frames, time_info, status):
        if status:
            self.status = str(status)
        # De callback doet alleen het hoogst nodige: tijdstempel + kopie in de wachtrij. Rekenen gebeurt in _loop.
        try:
            self.q.put_nowait((now(), indata[:, 0].copy()))
        except queue.Full:
            self.dropped += 1
            self.status = "audio loopt achter: %d blokken overgeslagen" % self.dropped

    def start(self):
        self.running = True
        self.stream.start()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.running:
            try:
                t_cb, x = self.q.get(timeout=0.2)
            except queue.Empty:
                continue
            # WAV schrijven: float (-1..1) -> 16-bit integers. Het slot voorkomt dat set_recording tegelijk het bestand sluit.
            with self.wav_lock:
                if self.wav is not None:
                    self.wav.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
            try:
                for t, vals in self.an.process(t_cb, x):
                    self.latest = vals
                    self.session.feed_audio(t, vals)
            except Exception as e:                      # één fout mag de stem niet stilleggen
                self.status = "%s: %s" % (type(e).__name__, e)

    def set_recording(self, path):
        """path = bestandsnaam om te beginnen, None om te stoppen."""
        with self.wav_lock:
            if self.wav is not None:
                self.wav.close()
                self.wav = None
            if path:
                self.wav = wave.open(path, "wb")
                self.wav.setnchannels(1)
                self.wav.setsampwidth(2)
                self.wav.setframerate(self.fs)

    def stop(self):
        self.running = False
        try:
            self.stream.stop()
            self.stream.close()
        except Exception:
            pass
        self.set_recording(None)


# ======================================================================
# 11. VRAGEN, SAMENVATTING EN AFWIJKING T.O.V. CONTROLEVRAGEN
# ----------------------------------------------------------------------
# WAT:    - Question: één gestelde vraag met alle metingen uit het antwoordvenster.
#         - summarize(): vat dat venster samen tot één getal per meting (zie "agg" in het register).
#         - compute_deviation(): de kern van het kleurensysteem.
# WAAROM: Rood/groen betekent "wijkt af van jouw controlevragen", niet "liegt".
# HOE:    Antwoordvenster = vanaf Spatie ("testpersoon praat") tot het einde, maximaal 20 s.
#         Per meting:  referentie = gemiddelde over de CONTROLEvragen
#                      spreiding  = gepoolde standaardafwijking binnen controle- en irrelevante
#                                   vragen, met een ondergrens (5% van de referentie of min_scale)
#                      z = (waarde van de vraag - referentie) / spreiding
#         Kleur: |z| <= 1 groen, 2 geel, >= 3 rood (richting staat als pijltje erbij).
#         Totaalscore van een vraag = gemiddelde van min(|z|, 4) over alle ingeschakelde metingen.
#         Kleuren verschijnen pas bij >= 2 controle- en >= 1 irrelevante vraag (met antwoord >= 2 s).
# ======================================================================

KIND_NAME = {"R": "Relevant", "I": "Irrelevant", "C": "Controle"}
MIN_SAMPLES = 10


class Question:
    def __init__(self, qid, kind, note, t_start):
        self.id, self.kind, self.note, self.t_start = qid, kind, note, t_start
        self.t_turn = self.t_last = self.t_onset = self.t_speech_last = None
        # acc = alle losse waarden binnen het antwoordvenster (voor gemiddelde/spreiding/aandeel).
        # cnt/n = optelling voor 'rate'-metingen (events per minuut).
        self.acc = {k: [] for k, m in METING.items() if m["agg"] in ("mean", "std", "frac")}
        self.cnt = {k: 0.0 for k, m in METING.items() if m["agg"] == "rate"}
        self.n = {k: 0 for k in self.cnt}
        self.nvid = 0
        self.finalized, self.ok, self.win_s, self.values = False, False, 0.0, {}
        self.base_ok, self.discarded = False, False

    def window_s(self):
        if self.t_turn is None or self.t_last is None:
            return 0.0
        return float(min(ANSWER_MAX_S, max(0.0, self.t_last - self.t_turn)))


def summarize(q, win_s):
    # Eén getal per meting, afhankelijk van 'agg' in het register:
    #  mean/frac = gemiddelde, std = spreiding, rate = events per minuut, single = rt/resp_len.
    #  Te weinig metingen (MIN_SAMPLES) -> None, liever geen getal dan een onbetrouwbaar getal.
    out = {}
    for key, m in METING.items():
        agg = m["agg"]
        if agg in ("mean", "std", "frac"):
            a = q.acc[key]
            if len(a) < MIN_SAMPLES:
                out[key] = None
            else:
                out[key] = float(np.std(a)) if agg == "std" else float(np.mean(a))
        elif agg == "rate":
            ok = win_s >= MIN_ANSWER_S and q.nvid > 0 and q.n[key] >= 0.5 * q.nvid
            out[key] = q.cnt[key] * 60.0 / win_s if ok else None
        elif agg == "single":
            if key == "rt":
                out[key] = None if q.t_onset is None or q.t_turn is None else max(0.0, q.t_onset - q.t_turn)
            else:
                ok = q.t_onset is not None and q.t_speech_last is not None
                out[key] = max(0.0, q.t_speech_last - q.t_onset) if ok else None
    return out


class Rec:
    """Eenvoudige samenvatting van één vraag (uit een Question of uit vragen.csv)."""
    def __init__(self, qid, kind, note, ok, values, win_s=0.0):
        self.id, self.kind, self.note, self.ok, self.values, self.win_s = qid, kind, note, ok, values, win_s


def _mean(a):
    return float(sum(a) / len(a))


def compute_deviation(recs, enabled=None, min_control=MIN_CONTROL, min_irr=MIN_IRRELEVANT):
    enabled = set(METING) if enabled is None else set(enabled)
    good = [r for r in recs if r.ok]
    ctrl = [r for r in good if r.kind == "C"]
    irr = [r for r in good if r.kind == "I"]
    res = dict(ready=False, n_ctrl=len(ctrl), n_irr=len(irr), need_ctrl=min_control, need_irr=min_irr,
               ref={}, irr={}, scale={}, z={}, score={})
    if len(ctrl) < min_control or len(irr) < min_irr:
        return res
    res["ready"] = True
    for key, m in METING.items():
        if key not in enabled or m["agg"] == "none":
            continue
        cv = [r.values[key] for r in ctrl if r.values.get(key) is not None]
        if len(cv) < 2:
            continue
        # Referentie = gemiddelde van de controlevragen. Alles wordt hieraan afgemeten.
        ref = _mean(cv)
        # Gepoolde spreiding: som van kwadraten binnen de controle- én irrelevante vragen gedeeld door de
        # vrijheidsgraden. Zo gebruiken we ook de irrelevante vragen om te schatten hoeveel iemand van nature varieert.
        ss, dof = 0.0, 0
        for grp in (ctrl, irr):
            gv = [r.values[key] for r in grp if r.values.get(key) is not None]
            if len(gv) >= 2:
                mg = _mean(gv)
                ss += sum((x - mg) ** 2 for x in gv)
                dof += len(gv) - 1
        sd = math.sqrt(ss / dof) if dof > 0 else 0.0
        res["ref"][key] = ref
        # Ondergrens op de spreiding (5% van de referentie, of min_scale): met weinig vragen kan sd toevallig
        # bijna 0 zijn, en dan zou elk klein verschil als 'enorme afwijking' tellen.
        res["scale"][key] = max(sd, 0.0 if key in REL_FLOOR_UIT else REL_FLOOR * abs(ref), m["scale"])
        gi = [r.values[key] for r in irr if r.values.get(key) is not None]
        res["irr"][key] = _mean(gi) if gi else None
    for r in good:
        # z-score: hoeveel spreidingen wijkt deze vraag af van de controle-referentie (teken = richting).
        zs = {k: (r.values[k] - res["ref"][k]) / res["scale"][k]
              for k in res["ref"] if r.values.get(k) is not None}
        res["z"][r.id] = zs
        # Totaalscore = gemiddelde van |z|, met een plafond (Z_CAP), zodat één uitschieter niet alles bepaalt.
        use = [min(abs(z), Z_CAP) for z in zs.values()]
        res["score"][r.id] = _mean(use) if len(use) >= MIN_INDICATORS_FOR_SCORE else None
    return res


# ======================================================================
# 12. RINGBUFFER VOOR GRAFIEKEN
# ----------------------------------------------------------------------
#
# WAT:    Bewaart de laatste ~15 minuten van één meting als twee numpy-rijen (tijd, waarde).
# WAAROM: Grafieken hebben snel toegang nodig tot "de laatste 60 s" zonder Python-lijsten
#         om te zetten; NaN = geen meting (de lijn wordt dan onderbroken).
# HOE:    Vaste lengte, schrijfpositie loopt rond; get() geeft de juiste volgorde terug.
# ======================================================================

class RingSeries:
    def __init__(self, n=5000):
        self.n, self.i, self.lock = n, 0, threading.Lock()
        self.t, self.v = np.full(n, np.nan), np.full(n, np.nan)

    def add(self, t, v):
        with self.lock:
            j = self.i % self.n
            self.t[j] = t
            self.v[j] = np.nan if v is None else v
            self.i += 1

    def get(self, t_min):
        with self.lock:
            if self.i < self.n:
                t, v = self.t[:self.i].copy(), self.v[:self.i].copy()
            else:
                j = self.i % self.n
                t, v = np.concatenate([self.t[j:], self.t[:j]]), np.concatenate([self.v[j:], self.v[:j]])
        m = t >= t_min
        return t[m], v[m]

    def last(self):
        with self.lock:
            if self.i == 0:
                return None
            x = self.v[(self.i - 1) % self.n]
        return None if np.isnan(x) else float(x)


# ======================================================================
# 12b. EXTERNE METINGEN (vingerklem, bloeddrukmeter) HANDMATIG INVOEREN
# ----------------------------------------------------------------------
# WAT:    Waarden van andere apparaten (hartslag, SpO2, bloeddruk) typ je tijdens de sessie in; ze krijgen
#         de tijd van dat moment en komen als punten in de grafiek, in de tijdlijn en in extern.csv.
# WAAROM: Zo staat alles op dezelfde klok als de rest, zonder losse bestanden achteraf te hoeven koppelen.
# HOE:    - Typfoutcontrole: onmogelijke waarden (bijv. hartslag 720, SpO2 > 100) worden geweigerd, het veld blijft
#           gevuld zodat je het meteen kunt verbeteren.
#         - Corrigeren: elke invoer heeft een nummer. Op het tabblad "Extern" kun je een waarde wijzigen (de
#           oorspronkelijke waarde blijft in extern.csv staan), verwijderen of herstellen. "Ongedaan" verwijdert de
#           laatste invoer. Verwijderd = niet meer in grafiek/tijdlijn, wel zichtbaar in extern.csv met status.
#         - extern.csv wordt bij elke wijziging in zijn geheel opnieuw geschreven (het is klein), dus altijd actueel.
# ======================================================================

EXT_KANALEN = {"hr": ("Hartslag extern", "bpm"), "spo2": ("SpO2", "%"), "bp": ("Bloeddruk", "mmHg"),
               "ohm": ("Huidweerstand", "MOhm")}
# Volgorde van de invulvelden in het venster: (kanaal, kopje, voorbeeld in het veld). Ctrl/Cmd+1..4 volgt deze volgorde.
EXT_VELDEN = [("hr", "Hartslag", "bpm"), ("spo2", "SpO2", "%"), ("bp", "Bloeddruk", "124/81"), ("ohm", "Huidweerstand", "MOhm, max 20")]
EXT_SERIES = {"hr": ("hr_ext",), "spo2": ("spo2_ext",), "bp": ("bp_sys", "bp_dia"), "ohm": ("gsr",)}


def ext_plotwaarden(kanaal, v1, v2=None):
    """Waarden voor de grafiekbanen. Weerstand (MOhm) wordt geleiding in microSiemens: G = 1/R (1 MOhm = 1 uS).
    Geleiding stijgt als je zweet (meer spanning/stress), weerstand daalt dan; daarom tonen we geleiding."""
    if kanaal == "ohm":
        return (1.0 / v1,)
    return (v1, v2)


def parse_ext(kanaal, text):
    """Tekst -> (v1, v2). v2 alleen bij bloeddruk. ValueError met Nederlandse melding bij een onwaarschijnlijke waarde."""
    raw = text.strip()
    try:
        if kanaal == "bp":
            parts = [p for p in re.split(r"[\s/\\,;-]+", raw) if p]
            if len(parts) != 2:
                raise ValueError("Bloeddruk: typ boven en onder, bijv. 124/81.")
            sys_, dia = float(parts[0]), float(parts[1])
            if not (70 <= sys_ <= 260) or not (35 <= dia <= 160) or dia >= sys_:
                raise ValueError("Bloeddruk %g/%g lijkt niet te kloppen (boven 70-260, onder 35-160, boven > onder). Typ opnieuw." % (sys_, dia))
            return sys_, dia
        if kanaal == "ohm" and raw.lower() in ("ol", "o.l", "over"):
            return 20.0, None             # multimeter boven bereik (20M): we nemen de bovengrens, 0,05 uS
        v = float(raw.replace(",", "."))
    except ValueError as e:
        if "lijkt niet" in str(e) or "Bloeddruk:" in str(e):
            raise
        raise ValueError("%s niet herkend: typ een getal." % EXT_KANALEN[kanaal][0])
    lim = {"hr": (30, 220), "spo2": (70, 100), "ohm": (0.001, 20)}[kanaal]
    if not (lim[0] <= v <= lim[1]):
        raise ValueError("%s %g lijkt niet te kloppen (%g-%g). Typ opnieuw (boven bereik? typ OL)." % (EXT_KANALEN[kanaal][0], v, lim[0], lim[1]) if kanaal == "ohm" else
                         "%s %g lijkt niet te kloppen (%d-%d). Typ opnieuw." % (EXT_KANALEN[kanaal][0], v, lim[0], lim[1]))
    return v, None


def fmt_ext(kanaal, v1, v2=None):
    if kanaal == "bp":
        return "%g/%g mmHg" % (v1, v2)
    return "%g %s" % (v1, EXT_KANALEN[kanaal][1])


def raw_ext(kanaal, v1, v2=None):
    """De waarde zoals je hem zou typen (voor het wijzigen)."""
    return "%g/%g" % (v1, v2) if kanaal == "bp" else "%g" % v1


class ExtEntry:
    """Eén ingevoerde externe meting."""

    def __init__(self, eid, t, kanaal, v1, v2, cam_hr):
        self.id, self.t, self.kanaal, self.v1, self.v2, self.cam_hr = eid, t, kanaal, v1, v2, cam_hr
        self.deleted, self.orig = False, None     # orig = tekst van de oorspronkelijke waarde, als hij gewijzigd is

    def text(self):
        return fmt_ext(self.kanaal, self.v1, self.v2)

    def status(self):
        if self.deleted:
            return "verwijderd"
        return "gewijzigd (was %s)" % self.orig if self.orig else "ok"


def ext_koppel(vragen, entries):
    """Koppelt externe invoeren aan vragen. vragen = [(id, t_start, t_turn, venster_s)], entries = ExtEntry's.
    Een invoer hoort bij de laatste vraag die al begonnen was, tot de volgende vraag begint of tot EXT_NA_S seconden na
    het einde van het antwoord. Verwijderde invoeren tellen niet. -> {vraag-id: {meting: gemiddelde}}.
    Wordt zowel live (Session.ext_per_vraag) als achteraf (--extern-importeren) gebruikt, zodat beide gelijk rekenen."""
    qs = sorted(vragen, key=lambda v: v[1])
    live = [x for x in entries if not x.deleted]
    out = {}
    for i, (qid, t0, t_turn, w) in enumerate(qs):
        end = (t_turn + w if t_turn is not None else t0) + EXT_NA_S
        t1 = min(qs[i + 1][1] if i + 1 < len(qs) else float("inf"), end)
        acc = {}
        for x in live:
            if t0 <= x.t < t1:
                for k, v in zip(EXT_SERIES[x.kanaal], ext_plotwaarden(x.kanaal, x.v1, x.v2)):
                    if v is not None:
                        acc.setdefault(k, []).append(v)
        if acc:
            out[qid] = {k: float(np.mean(v)) for k, v in acc.items()}
    return out


def ext_tuples(entries):
    """ExtEntry's -> (t, kanaal, tekst, camera-hartslag, verwijderd, oorspronkelijk), gesorteerd op tijd (voor de tijdlijn)."""
    return sorted(((e.t, e.kanaal, e.text(), e.cam_hr, e.deleted, e.orig) for e in entries), key=lambda r: r[0])


# ======================================================================
# 13. DE SESSIE (vragen, beurten, opslag)
# ----------------------------------------------------------------------
# WAT:    Het "geheugen" van een meting: welke vraag loopt er, wie praat, en alle
#         binnenkomende metingen van video en audio. Schrijft de CSV-bestanden.
# WAAROM: Video- en audiothread leveren data aan; het dashboard leest hier alleen.
#         Eén slot (lock) zorgt dat threads elkaar niet in de weg zitten.
# HOE:    start_question(kind)  -> nieuwe vraag, beurt = afnemer
#         toggle_turn()         -> afnemer <-> testpersoon; bij testpersoon begint het antwoordvenster
#         Reactietijd = tijd tussen Spatie ("testpersoon") en het begin van de spraak.
#         Lengte reactie = van begin spraak tot de laatste spraak (antwoord klaar na 1,2 s stilte).
#         Bestanden:  video.csv, audio.csv, markers.csv, vragen.csv, meta.json
# ======================================================================

class Session:
    def __init__(self, folder, meta=None):
        # Eén (herbruikbaar) slot voor alle toestand van de sessie: video-thread, audio-thread en het dashboard
        # praten allemaal met dit object, en het slot voorkomt dat ze tegelijk dezelfde lijsten aanpassen.
        self.lock = threading.RLock()
        self.folder = folder
        os.makedirs(folder, exist_ok=True)
        self.meta = dict(meta or {})
        # Per meting een ringbuffer voor de grafieken (~15 min geschiedenis). Los daarvan schrijft de sessie
        # ALLES naar de CSV's; de ringbuffers zijn alleen voor het scherm.
        self.series = {k: RingSeries(36000 if METING[k]["bron"] == "video" else 45000) for k in METING}   # ~15 min terugscrollen
        self.series["speech"] = RingSeries()
        self.series["db_raw"] = RingSeries()
        self.series["hr_q"] = RingSeries()
        self.series["pupil_q"] = RingSeries(36000)
        self.enabled = set(METING)
        # Toestand van de vragenronde: kind = soort (R/I/C) van de lopende vraag, turn = wie praat
        # ("afnemer" of "testpersoon"), q = het lopende Question-object, qid = teller voor de vraagnummers.
        self.kind, self.turn, self.q, self.qid = None, "afnemer", None, 0
        self.questions, self.resp_active = [], False
        self.rt_carry = False        # True = er werd nog gesproken toen de beurt wisselde (staart van de vraag)
        # seg = tijdsblokken per naam ({naam: [[start, einde], ...]}), bijv. "turn", "q_R", "speech".
        # ev = tijdstippen van losse gebeurtenissen (knipperen enz.). Die gebruikt o.a. de achtergrondkleur van de grafiek.
        self.seg, self.ev = {}, {}
        self.msg, self.closed = "", False
        self.n_video = self.n_audio = 0
        # Kolomkoppen van video.csv en audio.csv: eerst context (tijd, vraag, beurt, 'in_window' = telt mee in het
        # antwoordvenster), dan alle metingen. Zo is elke rij later te koppelen aan de vraag waarbij hij hoort.
        self.vcols = ["t", "frame", "face", "calibrated", "q_id", "q_kind", "turn", "in_window"] + VIDEO_KEYS + VIDEO_EXTRA
        self.acols = ["t", "q_id", "q_kind", "turn", "in_window"] + AUDIO_KEYS + EXTRA_AUDIO + ["db_raw"]
        self._open("video.csv", "vf", "vw", self.vcols)
        self._open("audio.csv", "af", "aw", self.acols)
        self._open("markers.csv", "mf", "mw", ["t", "type", "a", "b"])
        self.mlock = threading.Lock()
        self.marks = []                                  # alle markers ook in het geheugen (voor de tijdlijn)
        self.ext, self.ext_id, self.ext_version = [], 0, 0   # externe metingen (zie 12b); version telt wijzigingen voor het scherm
        self.write_extern()
        self.save_meta()

    def _open(self, name, fa, wa, header):
        fh = open(os.path.join(self.folder, name), "w", newline="")
        w = csv.writer(fh)
        w.writerow(header)
        setattr(self, fa, fh)
        setattr(self, wa, w)

    # ---- markeringen en tijdlijn ---------------------------------------------------------
    # mark() = marker met de HUIDIGE tijd (voor acties van de gebruiker); _marker() hieronder krijgt de tijd mee
    # (voor gebeurtenissen die in video/audio-threads ontdekt worden).
    def mark(self, typ, a="", b=""):
        t = now()
        with self.mlock:
            # Elke marker gaat naar markers.csv én naar het geheugen (self.marks), waar de tijdlijn uit leest.
            self.mw.writerow(["%.3f" % t, typ, a, b])
            self.marks.append((t, typ, str(a), str(b)))
            self.mf.flush()

    def _marker(self, t, typ, a="", b=""):
        with self.mlock:
            self.mw.writerow(["%.3f" % t, typ, a, b])
            self.marks.append((t, typ, str(a), str(b)))
            if typ not in EVENT_KEYS:
                self.mf.flush()

    # Houdt tijdsblokken bij: on=True opent een nieuw blok [t, None], on=False sluit het open blok.
    # Max. 400 blokken per naam bewaard, zodat het geheugen niet groeit.
    def _seg_set(self, name, t, on):
        s = self.seg.setdefault(name, [])
        if on and (not s or s[-1][1] is not None):
            s.append([t, None])
            if len(s) > 400:
                s.pop(0)
        elif not on and s and s[-1][1] is None:
            s[-1][1] = t

    def timeline(self, t_now, span):
        """-> (segmenten {naam: [(t0,t1)]}, events {naam: [t]}) binnen de laatste 'span' seconden."""
        with self.lock:
            segs = {n: [(max(a, t_now - span), (t_now if b is None else b)) for a, b in s
                        if (b is None or b >= t_now - span)] for n, s in self.seg.items()}
            evs = {n: [x for x in e if x >= t_now - span] for n, e in self.ev.items()}
        return segs, evs

    # ---- vragen en beurten ---------------------------------------------------------------
    # Is tijdstip t binnen het antwoordvenster? Dat loopt vanaf de beurt van de testpersoon tot de vraag
    # wordt afgerond, met een maximum van ANSWER_MAX_S seconden. Alleen data in dit venster telt mee voor de vraag.
    def _in_window(self, t):
        q = self.q
        return (q is not None and not q.finalized and self.turn == "testpersoon"
                and q.t_turn is not None and t - q.t_turn <= ANSWER_MAX_S)

    def _finalize(self, t):
        q = self.q
        if q is None or q.finalized:
            return
        # Vraag afronden: lengte van het venster bepalen, alle metingen samenvatten tot één getal per meting en
        # de vraag opslaan. 'ok' = lang genoeg (MIN_ANSWER_S) en niet handmatig genegeerd.
        q.win_s = q.window_s()
        q.values = summarize(q, q.win_s)
        q.base_ok = q.t_turn is not None and q.win_s >= MIN_ANSWER_S
        q.ok = q.base_ok and not q.discarded
        q.finalized = True
        self.questions.append(q)
        self._seg_set("turn", t, False)
        self._seg_set("resp", t, False)
        self.resp_active = False
        self._marker(t, "antwoord_klaar", q.id, "%.1f" % q.win_s)
        self.write_questions()

    def start_question(self, kind, note=""):
        with self.lock:
            t = now()
            self._finalize(t)
            if self.kind:
                self._seg_set("q_" + self.kind, t, False)
            self.qid += 1
            # Nieuwe vraag: de vorige wordt eerst afgerond (ook als je er direct een nieuwe r/i/c achteraan drukt).
            # De beurt begint bij de afnemer; met Spatie geef je de beurt aan de testpersoon.
            self.q, self.kind, self.turn = Question(self.qid, kind, note, t), kind, "afnemer"
            self._seg_set("q_" + kind, t, True)
            self._marker(t, "vraag_start", kind, "%d|%s" % (self.qid, note.replace("|", "/")))
            self.msg = "Vraag %d (%s) gestart. Spatie zodra de testpersoon begint." % (self.qid, KIND_NAME[kind])

    def pause(self):
        with self.lock:
            t = now()
            self._finalize(t)
            if self.kind:
                self._seg_set("q_" + self.kind, t, False)
            self.kind, self.q, self.turn = None, None, "afnemer"
            self._marker(t, "pauze")
            self.msg = "Pauze."

    def discard_last(self):
        """Laatste afgeronde vraag negeren (bijv. onderbroken) of weer herstellen."""
        with self.lock:
            if not self.questions:
                self.msg = "Er is nog geen afgeronde vraag om te negeren."
                return
            q = self.questions[-1]
            if not q.base_ok:
                self.msg = "Vraag %d telde al niet mee (te kort antwoord)." % q.id
                return
            q.discarded = not q.discarded
            q.ok = q.base_ok and not q.discarded
            self._marker(now(), "vraag_genegeerd" if q.discarded else "vraag_hersteld", q.id)
            self.write_questions()
            self.msg = "Vraag %d wordt %s." % (q.id, "GENEGEERD" if q.discarded else "weer meegeteld")

    def toggle_turn(self):
        with self.lock:
            t = now()
            if self.q is None:
                self.msg = "Kies eerst een vraagsoort (r / i / c)."
                return
            if self.turn == "afnemer":
                if self.q.finalized:
                    self.msg = "Dit antwoord is al afgerond. Kies een nieuwe vraag (r / i / c)."
                    return
                self.turn, self.resp_active = "testpersoon", False
                # Klonk er op dit moment nog spraak (de laatste woorden van de vraag, of het 0,4 s nahangen van de
                # spraakdetectie)? Dan telt die niet als antwoord: de reactietijd begint pas bij nieuwe spraak na een stilte.
                self.rt_carry = self.series["speech"].last() == 1.0
                # Hier begint het antwoordvenster: t_turn = start, t_last = laatste moment met data (groeit mee).
                self.q.t_turn = self.q.t_last = t
                self._seg_set("turn", t, True)
                self._marker(t, "beurt", "testpersoon", self.q.id)
                self.msg = "Testpersoon praat (antwoordvenster loopt)."
            else:
                self.turn = "afnemer"
                self._marker(t, "beurt", "afnemer", self.q.id)
                # De testpersoon is klaar: de beurt gaat terug naar de afnemer en het antwoordvenster wordt afgerond.
                self._finalize(t)
                self.msg = "Antwoord afgerond. Kies de volgende vraag."

    # ---- binnenkomende metingen -----------------------------------------------------------
    # Stopt de waarden van dit frame in het antwoord van de lopende vraag:
    # 'rate'-metingen worden opgeteld (cnt), de rest verzameld in een lijst (acc) voor gemiddelde/spreiding.
    def _accumulate(self, vals, keys, video):
        q = self.q
        if video:
            q.nvid += 1
        for k in keys:
            v = vals.get(k)
            if v is None:
                continue
            if k == "pupil" and (vals.get("pupil_q") or 0.0) < PUPIL_Q_COMPARE:
                continue                      # onzekere pupilwaarden tellen niet mee in de vergelijking
            if k in q.cnt:
                q.cnt[k] += v
                q.n[k] += 1
            elif k in q.acc:
                q.acc[k].append(v)

    # Antwoordvenster te lang (> ANSWER_MAX_S)? Dan automatisch afronden, ook als niemand op Spatie drukt.
    def _check_cap(self, t):
        q = self.q
        if q is not None and not q.finalized and q.t_turn is not None and t - q.t_turn > ANSWER_MAX_S:
            self._finalize(t)

    def feed_video(self, t, vals, frame=0, calibrated=True):
        with self.lock:
            if self.closed:
                return
            # Eerst controleren of het venster verlopen is, dan pas de nieuwe data verwerken.
            self._check_cap(t)
            inw = self._in_window(t)
            for k in VIDEO_KEYS:
                # Voor de grafieken: ook None wordt toegevoegd (wordt NaN = onderbreking in de lijn).
                self.series[k].add(t, vals.get(k))
            self.series["hr_q"].add(t, vals.get("hr_q"))
            self.series["pupil_q"].add(t, vals.get("pupil_q"))
            if inw:
                self.q.t_last = t
                self._accumulate(vals, VIDEO_KEYS, True)
            # Gebeurtenissen (knipperen, blikverandering, verzitten) staan per frame als 0/1; bij een 1 maken we een marker.
            for k in EVENT_KEYS:
                if vals.get(k) == 1.0:
                    self.ev.setdefault(k, []).append(t)
                    self._marker(t, k)
            self._seg_set("hand_face", t, vals.get("hand_face") == 1.0)
            self._seg_set("fidget_on", t, vals.get("fidget_on") == 1.0)
            # Eén CSV-rij per frame: context-kolommen + alle metingen (lege cel = geen meting).
            row = ["%.3f" % t, frame, int(any(vals.get(k) is not None for k in ("ear", "yaw"))), int(calibrated),
                   self.q.id if self.q else "", self.kind or "", self.turn, int(inw)]
            row += ["" if vals.get(k) is None else "%.5g" % vals[k] for k in VIDEO_KEYS + VIDEO_EXTRA]
            self.vw.writerow(row)
            self.n_video += 1
            if self.n_video % 60 == 0:
                self.vf.flush()

    def feed_audio(self, t, vals):
        with self.lock:
            if self.closed:
                return
            self._check_cap(t)
            inw = self._in_window(t)
            for k in AUDIO_KEYS:
                self.series[k].add(t, vals.get(k))
            # Spraak-aan/uit bijhouden voor de tijdlijn en de reactietijd-logica hieronder.
            sp = vals.get("speech") == 1.0
            self.series["speech"].add(t, 1.0 if sp else 0.0)
            self.series["db_raw"].add(t, vals.get("db_raw"))
            self._seg_set("speech", t, sp)
            q = self.q
            if inw:
                q.t_last = max(q.t_last or t, t)
                self._accumulate(vals, AUDIO_KEYS, False)
                # Reactietijd = begin van de eerste NIEUWE spraak na het begin van het antwoordvenster. Spraak die al
                # aanstond bij het wisselen van de beurt is de staart van de vraag (vroeger gaf dat altijd 0,000).
                carry_onset = None
                if sp and self.rt_carry:
                    if t - q.t_turn > RT_CARRY_MAX_S:         # blijft maar doorgaan: direct antwoord, reactietijd ~0
                        self.rt_carry, carry_onset = False, q.t_turn
                    else:
                        sp = False                             # nog de staart van de vraag: niet meetellen
                elif not sp:
                    self.rt_carry = False                      # stilte geweest: vanaf nu telt nieuwe spraak
                if sp:
                    # Spraak begint in het antwoordvenster. De EERSTE keer legt dat de reactietijd vast (begin spraak min begin venster).
                    if not self.resp_active:
                        self.resp_active = True
                        onset = max(carry_onset or vals.get("speech_t0") or t, q.t_turn)
                        if q.t_onset is None:
                            q.t_onset = onset
                            self._seg_set("rt", q.t_turn, True)
                            self._seg_set("rt", onset, False)
                            self._marker(t, "reactietijd", "%.3f" % max(0.0, onset - q.t_turn), q.id)
                        self._seg_set("resp", onset, True)
                    q.t_speech_last = vals.get("speech_last") or t
                # Spraak is voorbij als het langer dan RESP_END_SILENCE_S stil is: dan eindigt de 'reactie' (lengte reactie).
                elif self.resp_active and t - (vals.get("speech_last") or t) >= RESP_END_SILENCE_S:
                    self.resp_active = False
                    self._seg_set("resp", q.t_speech_last or t, False)
                    self._marker(t, "reactie_einde", "%.3f" % ((q.t_speech_last or t) - q.t_onset), q.id)
            row = ["%.3f" % t, q.id if q else "", self.kind or "", self.turn, int(inw)]
            row += ["" if vals.get(k) is None else "%.5g" % vals[k] for k in AUDIO_KEYS + EXTRA_AUDIO + ["db_raw"]]
            self.aw.writerow(row)
            self.n_audio += 1
            if self.n_audio % 200 == 0:
                self.af.flush()

    # ---- resultaten voor het dashboard ----------------------------------------------------
    def live_results(self):
        """-> (lijst Rec incl. lopende vraag, afwijking). Lopende vraag telt voorlopig mee."""
        with self.lock:
            # Rec = lichte kopie van een vraag; zo rekent compute_deviation hetzelfde voor live en voor --analyse.
            ex = self.ext_per_vraag()                      # externe metingen per vraag (gemiddelde)
            recs = [Rec(q.id, q.kind, q.note, q.ok, dict(q.values, **ex.get(q.id, {})), q.win_s) for q in self.questions]
            q = self.q
            if q is not None and not q.finalized and q.t_turn is not None:
                w = q.window_s()
                recs.append(Rec(q.id, q.kind, q.note, w >= MIN_ANSWER_S, dict(summarize(q, w), **ex.get(q.id, {})), w))
            dev = compute_deviation(recs, self.enabled)
        return recs, dev

    # ---- externe metingen (handmatig ingevoerd) -------------------------------------------------
    def ext_per_vraag(self):
        """-> {vraag-id: {meting: gemiddelde}}. Een invoer hoort bij de laatste vraag die al begonnen was, tot de
        volgende vraag begint of tot EXT_NA_S seconden na het einde van het antwoord (dus niet bij een vraag van
        een kwartier eerder). Verwijderde invoeren tellen niet. Zonder invoer bij een vraag: geen waarde."""
        qs = list(self.questions)
        if self.q is not None and not self.q.finalized:
            qs.append(self.q)
        return ext_koppel([(q.id, q.t_start, q.t_turn, q.win_s if q.finalized else q.window_s()) for q in qs], self.ext)

    def ext_add(self, kanaal, text):
        """Voegt een externe meting toe. -> (gelukt, melding). Bij een typfout wordt niets opgeslagen."""
        try:
            v1, v2 = parse_ext(kanaal, text)
        except ValueError as e:
            return False, str(e)
        with self.lock:
            t = now()
            self.ext_id += 1
            cam = self.series["hr"].last() if kanaal == "hr" else None   # camera-schatting op dit moment, ter vergelijking
            e = ExtEntry(self.ext_id, t, kanaal, v1, v2, cam)
            self.ext.append(e)
            self._ext_changed("extern_toegevoegd", e)
            extra = ""
            if kanaal == "hr":
                extra = " (camera-schatting: %s)" % fmt(cam)
            self.msg = "%s opgeslagen als invoer %d%s." % (e.text(), e.id, extra)
        return True, self.msg

    def ext_edit(self, eid, text):
        with self.lock:
            e = next((x for x in self.ext if x.id == eid), None)
            if e is None:
                return False, "Invoer niet gevonden."
            try:
                v1, v2 = parse_ext(e.kanaal, text)
            except ValueError as err:
                return False, str(err)
            if e.orig is None:
                e.orig = e.text()
            e.v1, e.v2, e.deleted = v1, v2, False
            self._ext_changed("extern_gewijzigd", e)
            self.msg = "Invoer %d gewijzigd naar %s (was %s)." % (e.id, e.text(), e.orig)
        return True, self.msg

    def ext_toggle_delete(self, eid):
        with self.lock:
            e = next((x for x in self.ext if x.id == eid), None)
            if e is None:
                return
            e.deleted = not e.deleted
            self._ext_changed("extern_verwijderd" if e.deleted else "extern_hersteld", e)
            self.msg = "Invoer %d (%s) %s." % (e.id, e.text(), "verwijderd" if e.deleted else "hersteld")

    def ext_undo_last(self):
        """De laatste (niet verwijderde) invoer ongedaan maken."""
        with self.lock:
            left = [x for x in self.ext if not x.deleted]
            if not left:
                self.msg = "Geen invoer om ongedaan te maken."
                return
            self.ext_toggle_delete(left[-1].id)

    def _ext_changed(self, typ, e):
        """Na elke wijziging: marker (logboek), grafiekseries opnieuw opbouwen en extern.csv herschrijven."""
        self._marker(now(), typ, e.id, "%s|%s" % (e.kanaal, e.text()))
        for keys in EXT_SERIES.values():
            for k in keys:
                self.series[k] = RingSeries(2000)
        for x in sorted(self.ext, key=lambda r: r.t):
            if x.deleted:
                continue
            vals = ext_plotwaarden(x.kanaal, x.v1, x.v2)
            for k, v in zip(EXT_SERIES[x.kanaal], vals):
                self.series[k].add(x.t, v)
        self.ext_version += 1
        self.write_extern()
        self.write_questions()          # externe waarden horen ook in vragen.csv (zij tellen mee in de vergelijking)

    def ext_entries(self):
        with self.lock:
            return list(self.ext)

    def ext_snapshot(self):
        with self.lock:
            return ext_tuples(self.ext)

    def write_extern(self):
        """extern.csv volledig herschrijven (via een tijdelijk bestand, zodat er nooit een half bestand staat)."""
        path = os.path.join(self.folder, "extern.csv")
        tmp = path + ".tmp"
        with open(tmp, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["id", "t", "kanaal", "waarde1", "waarde2", "camera_hr", "status", "oorspronkelijk"])
            for e in self.ext:
                w.writerow([e.id, "%.3f" % e.t, e.kanaal, "%g" % e.v1, "" if e.v2 is None else "%g" % e.v2,
                            "" if e.cam_hr is None else "%.1f" % e.cam_hr, "verwijderd" if e.deleted else "ok", e.orig or ""])
        os.replace(tmp, path)

    # Schrijft vragen.csv opnieuw (na elke afgeronde of genegeerde vraag), zodat er bij een crash niets verloren is.
    def write_questions(self):
        keys = [k for k, m in METING.items() if m["agg"] != "none"]
        with open(os.path.join(self.folder, "vragen.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["id", "soort", "notitie", "t_start", "t_beurt", "venster_s", "ok", "genegeerd"] + keys)
            ex = self.ext_per_vraag()
            for q in self.questions:
                vals = dict(q.values, **ex.get(q.id, {}))
                w.writerow([q.id, q.kind, q.note, "%.2f" % q.t_start,
                            "" if q.t_turn is None else "%.2f" % q.t_turn, "%.2f" % q.win_s, int(q.ok), int(q.discarded)]
                           + ["" if vals.get(k) is None else "%.6g" % vals[k] for k in keys])

    def save_meta(self, **extra):
        self.meta.update(extra)
        with open(os.path.join(self.folder, "meta.json"), "w") as fh:
            json.dump(self.meta, fh, indent=2, default=str)

    def close(self):
        with self.lock:
            t = now()
            # Sluiten: lopende vraag afronden, alle open tijdsblokken sluiten en de bestanden netjes dichtdoen.
            self._finalize(t)
            self.write_questions()
            for name in list(self.seg):
                self._seg_set(name, t, False)
            self.closed = True
            for fh in (self.vf, self.af, self.mf):
                fh.close()
            self.save_meta(einde=datetime.now().isoformat(timespec="seconds"),
                           frames_video=self.n_video, frames_audio=self.n_audio)


# ======================================================================
# 14. ACHTERAF ANALYSEREN (--analyse)
# ----------------------------------------------------------------------
# WAT:    Leest vragen.csv van een eerdere sessie en rekent de afwijking opnieuw uit,
#         eventueel zonder bepaalde indicatoren (--zonder) of met alleen bepaalde (--alleen).
# WAAROM: Zo kun je kijken hoe de uitkomst verandert als je een indicator wel/niet meeneemt.
#         Voor andere vensters of eigen statistiek zijn video.csv/audio.csv/markers.csv
#         direct te laden in bijvoorbeeld pandas.
# HOE:    Zelfde compute_deviation() als in het dashboard. Resultaat: tabel op het scherm +
#         analyse.csv in de sessiemap.
# ======================================================================

def run_analysis(folder, zonder="", alleen=""):
    """folder = één sessiemap of een lijst sessiemappen (dan worden alle vragen samengevoegd;
    gebruik dat alleen voor sessies van dezelfde persoon, want de controlevragen vormen dan één referentie)."""
    folders = [folder] if isinstance(folder, str) else list(folder)
    recs = []
    for fi, fo in enumerate(folders, 1):
        path = os.path.join(fo, "vragen.csv")
        if not os.path.exists(path):
            print("Geen vragen.csv in", fo)
            return
        with open(path, newline="") as fh:
            for row in csv.DictReader(fh):
                vals = {k: (float(row[k]) if row.get(k) not in (None, "") else None) for k in METING if k in row}
                qid = int(row["id"]) if len(folders) == 1 else len(recs) + 1
                note = row["notitie"] if len(folders) == 1 else "s%d: %s" % (fi, row["notitie"])
                recs.append(Rec(qid, row["soort"], note, row["ok"] == "1", vals, float(row["venster_s"])))
    folder = folders[0]
    # --zonder en --alleen bepalen welke metingen meetellen; zo zie je wat het weglaten van een meting doet.
    excl = {x.strip() for x in zonder.split(",") if x.strip()}
    incl = {x.strip() for x in alleen.split(",") if x.strip()} or set(METING)
    unknown = (excl | incl) - set(METING)
    if unknown:
        print("Onbekende indicator(en):", ", ".join(sorted(unknown)), "\nBeschikbaar:", ", ".join(METING))
        return
    # Precies dezelfde berekening als in het dashboard (compute_deviation), dus de uitkomsten zijn gelijk.
    dev = compute_deviation(recs, incl - excl)
    print("Vragen: %d (controle ok: %d, irrelevant ok: %d)" % (len(recs), dev["n_ctrl"], dev["n_irr"]))
    if not dev["ready"]:
        print("Te weinig afgeronde vragen: nodig >= %d controle en >= %d irrelevant (antwoord >= %.0f s)."
              % (dev["need_ctrl"], dev["need_irr"], MIN_ANSWER_S))
        return
    ids = [r.id for r in recs if r.ok]
    print("\n%-34s %10s %10s " % ("Indicator", "controle", "irrelevant") + " ".join("%7s" % ("#%d%s" % (r.id, r.kind)) for r in recs if r.ok))
    for k in dev["ref"]:
        zs = " ".join("%+7.1f" % dev["z"][i][k] if k in dev["z"][i] else "%7s" % "--" for i in ids)
        irr = dev["irr"][k]
        print("%-34s %10.3g %10s %s" % (METING[k]["label"][:34], dev["ref"][k], "--" if irr is None else "%.3g" % irr, zs))
    print("\nAfwijking t.o.v. controlevragen (gemiddelde |z|; 0 = gelijk, >= 2 sterk afwijkend):")
    for r in recs:
        if r.ok:
            s = dev["score"].get(r.id)
            print("  #%-3d %-11s %-30s %s" % (r.id, KIND_NAME[r.kind], r.note[:30], "--" if s is None else "%.2f" % s))
    out = os.path.join(folder if len(folders) == 1 else ".", "analyse.csv")
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "soort", "notitie", "score"] + list(dev["ref"]))
        for r in recs:
            if r.ok:
                s = dev["score"].get(r.id)
                w.writerow([r.id, r.kind, r.note, "" if s is None else "%.3f" % s] +
                           ["%.3f" % dev["z"][r.id][k] if k in dev["z"][r.id] else "" for k in dev["ref"]])
    print("\nGemiddelde afwijking per vraagsoort:")
    for kind in ("C", "I", "R"):
        sc = [dev["score"][r.id] for r in recs if r.ok and r.kind == kind and dev["score"].get(r.id) is not None]
        print("  %-11s %s  (n=%d)" % (KIND_NAME[kind], "--" if not sc else "%.2f" % (sum(sc) / len(sc)), len(sc)))
    print("\nOpgeslagen:", out)


# ======================================================================
# 14b. EXTERNE METINGEN ACHTERAF TOEVOEGEN (--extern-importeren)
# ----------------------------------------------------------------------
# WAT:    Leest een CSV met externe metingen (hartslag, SpO2, bloeddruk, ohm) die je tijdens de sessie niet kon typen
#         en voegt ze toe aan een opgeslagen sessie.
# WAAROM: Tijdens het afnemen van vragen heb je soms geen hand over om in te vullen.
# HOE:    Elke rij krijgt een tijdstip: of 'tijd' (mm:ss = tijd in het programma, zoals in tijdlijn.txt; uu:mm:ss =
#         kloktijd, omgerekend via meta.json) of 'vraag' (C2 = tweede controlevraag, R1, I3: zoals in de tijdlijn).
#         Daarna worden extern.csv, vragen.csv (de externe kolommen) en tijdlijn.txt opnieuw geschreven.
# ======================================================================

EXT_KOLOM = {"hartslag": "hr", "hr": "hr", "spo2": "spo2", "bloeddruk": "bp", "bd": "bp",
             "ohm": "ohm", "weerstand": "ohm", "mohm": "ohm"}


def _tijd_naar_s(text, meta):
    """'02:15', '02:15,5' (programmatijd) of '14:32:10' (kloktijd) -> seconden op de programmaklok."""
    parts = text.strip().replace(",", ".").split(":")
    try:
        nums = [float(p) for p in parts]
    except ValueError:
        raise ValueError("tijd '%s' niet herkend (gebruik mm:ss of uu:mm:ss)" % text)
    if any(n < 0 for n in nums) or any(n >= 60 for n in nums[1:]):
        raise ValueError("tijd '%s' klopt niet (minuten en seconden moeten onder 60 zijn)" % text)
    if len(nums) == 2:
        return nums[0] * 60 + nums[1]
    if len(nums) == 3:
        if nums[0] >= 24:
            raise ValueError("tijd '%s' klopt niet (uren 0 tot 23)" % text)
        if "start" not in meta:
            raise ValueError("kloktijd kan niet omgerekend worden: meta.json mist de starttijd")
        start = datetime.fromisoformat(meta["start"])
        wall = start.replace(hour=int(nums[0]), minute=int(nums[1]), second=0, microsecond=0) + timedelta(seconds=nums[2])
        if wall < start - timedelta(hours=12):
            wall += timedelta(days=1)                       # sessie over middernacht
        return (wall - start).total_seconds() + float(meta.get("start_t", 0.0))
    raise ValueError("tijd '%s' niet herkend (gebruik mm:ss of uu:mm:ss)" % text)


def importeer_extern(folder, csv_path):
    folder = folder.rstrip("/")
    if not os.path.isfile(csv_path):
        print("Bestand niet gevonden:", csv_path)
        return
    for need in ("vragen.csv", "markers.csv"):
        if not os.path.exists(os.path.join(folder, need)):
            print("Geen %s in %s: is dit een sessiemap?" % (need, folder))
            return
    meta = {}
    try:
        with open(os.path.join(folder, "meta.json")) as fh:
            meta = json.load(fh)
    except (OSError, ValueError):
        pass
    # Vragen uit vragen.csv; de nummering per soort (C1, C2, R1, ...) is dezelfde als in de tijdlijn.
    with open(os.path.join(folder, "vragen.csv"), newline="") as fh:
        rd = csv.DictReader(fh)
        qfields, qrows = list(rd.fieldnames), list(rd)
    vragen, per_soort, teller = [], {}, {"R": 0, "I": 0, "C": 0}
    for r in qrows:
        teller[r["soort"]] += 1
        t0 = float(r["t_start"])
        tt = float(r["t_beurt"]) if r.get("t_beurt") else None
        vragen.append((int(r["id"]), t0, tt, float(r["venster_s"])))
        per_soort["%s%d" % (r["soort"], teller[r["soort"]])] = (t0, tt)
    # Bestaande externe invoeren.
    entries, epath = [], os.path.join(folder, "extern.csv")
    if os.path.exists(epath):
        with open(epath, newline="") as fh:
            for r in csv.DictReader(fh):
                e = ExtEntry(int(r["id"]), float(r["t"]), r["kanaal"], float(r["waarde1"]),
                             float(r["waarde2"]) if r.get("waarde2") else None,
                             float(r["camera_hr"]) if r.get("camera_hr") else None)
                e.deleted, e.orig = r.get("status") == "verwijderd", r.get("oorspronkelijk") or None
                entries.append(e)
    have = {(round(e.t, 2), e.kanaal, e.v1, e.v2) for e in entries}
    # Het invoerbestand: scheidingsteken ; of tab of komma (Excel NL slaat vaak met ; op).
    with open(csv_path, newline="", encoding="utf-8-sig") as fh:
        text = fh.read()
    head = text.splitlines()[0] if text.strip() else ""
    delim = ";" if ";" in head else ("\t" if "\t" in head else ",")
    rows = list(csv.reader(text.splitlines(), delimiter=delim))
    if len(rows) < 2:
        print("Het bestand heeft geen gegevens (een kopregel en minstens één rij nodig).")
        return
    cols = [c.strip().lower() for c in rows[0]]
    kan_cols = {i: EXT_KOLOM[c] for i, c in enumerate(cols) if c in EXT_KOLOM}
    tcol = cols.index("tijd") if "tijd" in cols else None
    vcol = cols.index("vraag") if "vraag" in cols else None
    if not kan_cols or (tcol is None and vcol is None):
        print("Kopregel niet herkend. Nodig: 'tijd' of 'vraag', plus een of meer van: hartslag, spo2, bloeddruk, ohm.")
        return
    nid, added, skipped, errors = max([e.id for e in entries] + [0]), 0, 0, 0
    for n, row in enumerate(rows[1:], 2):
        if not any(c.strip() for c in row):
            continue
        get = lambda i: row[i].strip() if i is not None and i < len(row) else ""
        try:
            if get(tcol):
                t = _tijd_naar_s(get(tcol), meta)
            elif get(vcol):
                key = get(vcol).upper().replace(" ", "")
                if key not in per_soort:
                    raise ValueError("vraag '%s' bestaat niet (gebruik bijv. C2, R1, I3)" % get(vcol))
                t0, tt = per_soort[key]
                t = (tt if tt is not None else t0) + 1.0    # net na het begin van het antwoord: hoort bij die vraag
            else:
                raise ValueError("geen tijd en geen vraag")
        except ValueError as err:
            print("Regel %d overgeslagen: %s" % (n, err))
            errors += 1
            continue
        for i, kan in kan_cols.items():
            if not get(i):
                continue
            try:
                v1, v2 = parse_ext(kan, get(i))
            except ValueError as err:
                print("Regel %d, %s overgeslagen: %s" % (n, cols[i], err))
                errors += 1
                continue
            if (round(t, 2), kan, v1, v2) in have:
                skipped += 1                                # dezelfde invoer stond er al (bijv. bestand twee keer gebruikt)
                continue
            nid += 1
            entries.append(ExtEntry(nid, t, kan, v1, v2, None))
            have.add((round(t, 2), kan, v1, v2))
            added += 1
    # Ook als er niets nieuws is toegevoegd rekenen we alles opnieuw door: zo werkt een handmatige aanpassing in extern.csv
    # (waarde veranderd of status op 'verwijderd') door in vragen.csv en tijdlijn.txt.
    # extern.csv opnieuw schrijven (zelfde indeling als tijdens de sessie).
    entries.sort(key=lambda e: e.t)
    with open(epath + ".tmp", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "t", "kanaal", "waarde1", "waarde2", "camera_hr", "status", "oorspronkelijk"])
        for e in entries:
            w.writerow([e.id, "%.3f" % e.t, e.kanaal, "%g" % e.v1, "" if e.v2 is None else "%g" % e.v2,
                        "" if e.cam_hr is None else "%.1f" % e.cam_hr, "verwijderd" if e.deleted else "ok", e.orig or ""])
    os.replace(epath + ".tmp", epath)
    # vragen.csv: externe kolommen opnieuw uit alle invoeren (dezelfde koppeling als live).
    ex = ext_koppel(vragen, entries)
    ext_keys = [k for k, m in METING.items() if m["agg"] == "ext"]
    for k in ext_keys:
        if k not in qfields:
            qfields.append(k)
    with open(os.path.join(folder, "vragen.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=qfields)
        w.writeheader()
        for r in qrows:
            vals = ex.get(int(r["id"]), {})
            for k in ext_keys:
                r[k] = "%.6g" % vals[k] if k in vals else ""
            w.writerow(r)
    # tijdlijn.txt opnieuw, met de nieuwe invoeren.
    marks = []
    with open(os.path.join(folder, "markers.csv"), newline="") as fh:
        for r in csv.DictReader(fh):
            try:
                marks.append((float(r["t"]), r["type"], r.get("a", ""), r.get("b", "")))
            except (ValueError, KeyError):
                pass
    if added:
        with open(os.path.join(folder, "markers.csv"), "a", newline="") as fh:
            csv.writer(fh).writerow(["%.3f" % (marks[-1][0] if marks else 0.0), "extern_geimporteerd", added, os.path.basename(csv_path)])
    write_timeline_file(os.path.join(folder, "tijdlijn.txt"), marks, ext_tuples(entries))
    n_q = len({qid for qid in ex})
    print("Toegevoegd: %d invoer(en) (%d dubbel overgeslagen, %d fouten). %d vraag/vragen hebben nu externe waarden." % (added, skipped, errors, n_q))
    print("Bijgewerkt: extern.csv, vragen.csv, tijdlijn.txt. Bekijk het met --bekijk of rekenmee met --analyse.")


# ======================================================================
# 15. MEDIAPIPE-TRACKER (camerabeeld -> landmarks)
# ----------------------------------------------------------------------
# WAT:    Draait MediaPipe Face Mesh, Hands en Pose op een frame.
# WAAROM: Dit is het enige stuk dat van MediaPipe afhangt; al het andere werkt op gewone
#         getallen (numpy). Vereist mediapipe==0.10.14 (oude "solutions"-API).
# HOE:    BGR -> RGB, landmarks (0..1) omrekenen naar pixels. Pose draait niet elk frame
#         (POSE_EVERY) om de M1 te sparen. draw() tekent mesh, irissen, handen en schouders.
# ======================================================================

class Tracker:
    def __init__(self):
        import mediapipe as mp
        if not hasattr(mp, "solutions"):
            raise RuntimeError("Deze mediapipe-versie heeft de 'solutions'-API niet. "
                               "Installeer:  pip install mediapipe==0.10.14")
        self.mp = mp
        self.face = mp.solutions.face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True,
                                                    min_detection_confidence=0.5, min_tracking_confidence=0.5)
        self.hands = mp.solutions.hands.Hands(max_num_hands=2, min_detection_confidence=0.7,
                                              min_tracking_confidence=0.5)
        self.pose = mp.solutions.pose.Pose(model_complexity=0, min_detection_confidence=0.5,
                                           min_tracking_confidence=0.5)

    def process(self, frame_bgr, run_pose):
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        fres, hres = self.face.process(rgb), self.hands.process(rgb)
        P = face_lms = pose = None
        if fres.multi_face_landmarks:
            face_lms = fres.multi_face_landmarks[0]
            P = np.array([(l.x * w, l.y * h, l.z * w) for l in face_lms.landmark], dtype=np.float64)
        hand_lms = hres.multi_hand_landmarks or []
        hands_px = [np.array([(l.x * w, l.y * h) for l in hl.landmark]) for hl in hand_lms]
        if run_pose:
            pres = self.pose.process(rgb)
            if pres.pose_landmarks:
                lm = pres.pose_landmarks.landmark
                pose = np.array([[lm[i].x * w, lm[i].y * h, lm[i].visibility] for i in POSE_IDX])
        return P, face_lms, hands_px, hand_lms, pose

    def draw(self, frame, face_lms, hand_lms, pose):
        mp = self.mp
        du, st, fm = mp.solutions.drawing_utils, mp.solutions.drawing_styles, mp.solutions.face_mesh
        if face_lms is not None:
            du.draw_landmarks(frame, face_lms, fm.FACEMESH_TESSELATION, landmark_drawing_spec=None,
                              connection_drawing_spec=st.get_default_face_mesh_tesselation_style())
            du.draw_landmarks(frame, face_lms, fm.FACEMESH_CONTOURS, landmark_drawing_spec=None,
                              connection_drawing_spec=st.get_default_face_mesh_contours_style())
            du.draw_landmarks(frame, face_lms, fm.FACEMESH_IRISES, landmark_drawing_spec=None,
                              connection_drawing_spec=st.get_default_face_mesh_iris_connections_style())
        for hl in hand_lms:
            du.draw_landmarks(frame, hl, mp.solutions.hands.HAND_CONNECTIONS,
                              st.get_default_hand_landmarks_style(), st.get_default_hand_connections_style())
        if pose is not None:
            pts = [(int(x), int(y)) for x, y, _ in pose]
            cv2.line(frame, pts[0], pts[1], (0, 200, 255), 3)
            for p in pts:
                cv2.circle(frame, p, 6, (0, 200, 255), -1)

    def close(self):
        for m in (self.face, self.hands, self.pose):
            m.close()


def eye_crops(frame, P, size=(200, 100)):
    """Uitsnede van beide ogen naast elkaar (RGB) voor het dashboard; None zonder gezicht."""
    if P is None:
        return None
    h, w = frame.shape[:2]
    tiles = []
    for idxs in ((R_OUT, R_IN, R_UP, R_LOW), (L_OUT, L_IN, L_UP, L_LOW)):
        pts = P[list(idxs), :2]
        c = pts.mean(axis=0)
        half_w = max(10.0, 1.1 * (pts[:, 0].max() - pts[:, 0].min()))
        half_h = half_w / 2
        x0, x1 = int(max(0, c[0] - half_w)), int(min(w, c[0] + half_w))
        y0, y1 = int(max(0, c[1] - half_h)), int(min(h, c[1] + half_h))
        if x1 - x0 < 8 or y1 - y0 < 4:
            return None
        tiles.append(cv2.resize(frame[y0:y1, x0:x1], size, interpolation=cv2.INTER_AREA))
    return cv2.cvtColor(np.hstack(tiles), cv2.COLOR_BGR2RGB)


# ======================================================================
# 16. VIDEO-WORKER (camera -> analyse, twee threads)
# ----------------------------------------------------------------------
# WAT:    Thread 1 leest de camera en schrijft (optioneel) ELK frame naar video.mp4.
#         Thread 2 pakt telkens het nieuwste frame, draait MediaPipe + VideoAnalyzer en
#         stuurt de metingen naar de Session. Het dashboard leest alleen 'vis' en 'fps'.
# WAAROM: Als de analyse even te traag is, slaat thread 2 frames over, maar de opname
#         (en het beeld) blijft vloeiend. Elk frame heeft een tijdstempel (zelfde klok als audio).
# HOE:    De camera wordt in de HOOFDTHREAD geopend (macOS vraagt daar om cameratoegang).
#         Opname: video.mp4 (ongewijzigd beeld, zonder mesh) + video_tijden.csv (frame -> tijd),
#         zodat je later exact kunt synchroniseren met audio.wav en de CSV's.
#         --video-delay: Continuity Camera loopt vaak 0,1-0,3 s achter; die tijd wordt van het
#         tijdstempel afgetrokken.
# ======================================================================

ROT = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def list_cameras(n=6):
    print("Camera's zoeken (0 t/m %d)..." % (n - 1))
    for i in range(n):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            ok, fr = cap.read()
            print("  %d: gevonden%s" % (i, ("  %dx%d" % (fr.shape[1], fr.shape[0])) if ok else " (geen beeld)"))
        cap.release()
    print("Gebruik:  python leugendetector3000.py --input <nummer>")


class VideoWorker:
    def __init__(self, session, source="0", res=CAMERA_RES, rotate=0, flip=False,
                 delay=0.0, calib_seconds=CALIB_SECONDS):
        self.session, self.rotate, self.flip, self.delay = session, rotate, flip, delay
        # Een getal = cameranummer, anders een pad naar een videobestand (handig om te testen).
        src = int(source) if str(source).isdigit() else source
        self.is_file = not isinstance(src, int)
        self.cap = cv2.VideoCapture(src)
        if not self.cap.isOpened():
            raise RuntimeError("Kan camera/video '%s' niet openen. Op macOS: geef VS Code/Terminal "
                               "cameratoegang (Systeeminstellingen > Privacy en beveiliging > Camera)." % source)
        if not self.is_file:
            w, h = (int(x) for x in res.lower().split("x"))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
            # Resolutie en 30 fps worden gevraagd; de camera kiest wat hij echt kan.
            self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.fps_nominal = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.analyzer = VideoAnalyzer(calib_seconds)
        self.running, self.eof, self.show_mesh, self.fps, self.error = False, False, True, 0.0, ""
        self.want_recal = False
        self.size = (0, 0)                     # echte beeldgrootte (breedte, hoogte) van de camera
        # lock+latest = het nieuwste frame (van capture- naar analyse-thread); new = seintje 'er is een nieuw frame';
        # vis = (beeld, ogen) dat het dashboard tekent.
        self.lock, self.new, self.latest, self.vis = threading.Lock(), threading.Event(), None, (None, None)
        self.rec_lock, self.rec_path, self.writer, self.times_fh, self.times_w, self.rec_n = threading.Lock(), None, None, None, None, 0

    def start(self):
        self.running = True
        self.threads = [threading.Thread(target=self._capture_loop, daemon=True),
                        threading.Thread(target=self._process_loop, daemon=True)]
        for th in self.threads:
            th.start()

    def set_recording(self, path):
        with self.rec_lock:
            self.rec_path = path
            if path is None:
                self._close_writer()

    def _close_writer(self):
        if self.writer is not None:
            self.writer.release()
            self.times_fh.close()
        self.writer = self.times_fh = self.times_w = None

    def _capture_loop(self):
        idx, fails = 0, 0
        while self.running:
            t_loop = time.perf_counter()
            ok, frame = self.cap.read()
            if not ok:
                if self.is_file:
                    self.eof = True
                    break
                fails += 1
                if fails > 600:
                    self.error = "Camera levert geen beeld meer."
                    break
                time.sleep(0.02)
                continue
            fails = 0
            # Tijdstempel van dit frame op de gedeelde klok. 'delay' corrigeert een camera die achterloopt (Continuity Camera).
            t = now() - self.delay
            if self.rotate in ROT:
                frame = cv2.rotate(frame, ROT[self.rotate])
            if self.flip:
                # Horizontaal omdraaien (spiegelen) van het BRONBEELD: dan kloppen ook analyse, links/rechts-
                # metingen en de opname met wat je ziet. Aan/uit met het vinkje, toets S of --flip.
                frame = cv2.flip(frame, 1)
            self.size = (frame.shape[1], frame.shape[0])
            with self.rec_lock:
                if self.rec_path and self.writer is None:
                    hh, ww = frame.shape[:2]
                    # Opname starten bij het eerste frame na het aanzetten: de resolutie weten we pas dan zeker.
                    self.writer = cv2.VideoWriter(self.rec_path, cv2.VideoWriter_fourcc(*"mp4v"),
                                                  self.fps_nominal, (ww, hh))
                    self.times_fh = open(self.rec_path.rsplit(".", 1)[0] + "_tijden.csv", "w", newline="")
                    self.times_w = csv.writer(self.times_fh)
                    self.times_w.writerow(["opname_frame", "t"])
                    self.rec_n = 0
                    self.session.mark("video_opname_start", os.path.basename(self.rec_path), "%.3f" % t)
                if self.writer is not None:
                    self.writer.write(frame)
                    # Per opgenomen frame de tijd erbij, zodat de video later exact te koppelen is aan de metingen.
                    self.times_w.writerow([self.rec_n, "%.3f" % t])
                    self.rec_n += 1
            with self.lock:
                self.latest = (frame, t, idx)
            self.new.set()
            idx += 1
            # Bij een videobestand: afremmen tot de echte snelheid, anders is het bestand in een paar seconden voorbij.
            if self.is_file:                                  # bestand: in "echte" snelheid afspelen
                time.sleep(max(0.0, 1.0 / self.fps_nominal - (time.perf_counter() - t_loop)))
        with self.rec_lock:
            self._close_writer()

    def _process_loop(self):
        try:
            tracker = Tracker()
        except Exception as e:
            self.error = str(e)
            return
        n, last = 0, time.perf_counter()
        while self.running:
            if not self.new.wait(0.2):
                if self.eof:
                    break
                continue
            self.new.clear()
            with self.lock:
                item = self.latest
            if item is None:
                continue
            frame, t, idx = item
            # Pose (schouders) is zwaar en verandert langzaam: slechts elk POSE_EVERY-e frame.
            run_pose = (n % POSE_EVERY == 0)
            n += 1
            try:
                # Herkalibreren moet in de analyse-thread gebeuren; de knop zet alleen een vlag.
                if self.want_recal:                         # herkalibreren in DEZE thread (geen race)
                    self.want_recal = False
                    self.analyzer.start_calibration(None)
                # Stap 1: MediaPipe -> gezichtspunten (P), handen, schouders. Stap 2: VideoAnalyzer rekent er metingen van.
                # Stap 3: Session krijgt de metingen. Stap 4: het beeld voor het dashboard wordt getekend.
                P, face_lms, hands_px, hand_lms, pose = tracker.process(frame, run_pose)
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if P is not None else None
                vals = self.analyzer.update(t, P, hands_px, pose, run_pose, gray, frame)
                self.session.feed_video(t, vals, idx, not self.analyzer.calibrating)
                eyes = eye_crops(frame, P)
                disp = frame.copy()
                if self.show_mesh:
                    tracker.draw(disp, face_lms, hand_lms, pose)
                    for poly in self.analyzer.rois:            # hartslag-gebieden (voorhoofd + wangen)
                        cv2.polylines(disp, [np.round(poly).astype(np.int32)], True, (255, 200, 0), 2)
                if disp.shape[1] > 800:
                    disp = cv2.resize(disp, (800, int(disp.shape[0] * 800 / disp.shape[1])))
                self.vis = (cv2.cvtColor(disp, cv2.COLOR_BGR2RGB), eyes)
            except Exception as e:                          # één slecht frame mag niets stilleggen
                self.error = "%s: %s" % (type(e).__name__, e)
            now_p = time.perf_counter()
            # Gemiddelde verwerkte frames per seconde (voor de statusregel).
            dt = now_p - last
            last = now_p
            if dt > 0:
                self.fps = 0.9 * self.fps + 0.1 / dt if self.fps else 1.0 / dt
        tracker.close()

    def recalibrate(self):
        self.want_recal = True
        self.session.mark("kalibratie_start")

    def stop(self):
        # Eerst wachten tot beide threads klaar zijn (max. 2 s elk), pas dan de camera loslaten: een release terwijl
        # een andere thread nog in cap.read() zit kan op macOS vastlopen of crashen.
        self.running = False
        for th in getattr(self, "threads", []):
            th.join(timeout=2.0)
        self.cap.release()


# ======================================================================
# 17. DASHBOARD: kleuren, meter, instellingenvenster
# ----------------------------------------------------------------------
# WAT:    Kleine bouwstenen voor het venster.
# WAAROM: Het kleurensysteem staat op één plek: groen = zoals bij controlevragen,
#         geel = ietwat afwijkend, rood = sterk afwijkend (|z| >= 3). Dit is AFWIJKING,
#         geen leugen/waarheid-oordeel.
# HOE:    dev_color(z) -> QColor. Meter = gekleurde balk met een streepje op de totaalscore
#         (gemiddelde |z|, 0 tot 3). SettingsDialog = vinkjes per meting; ze worden bewaard
#         in logs/instellingen.json en gelden voor de grafieken én de totaalscore.
# ======================================================================

KIND_COL = {"R": (230, 126, 34), "I": (52, 152, 219), "C": (155, 89, 182)}


# Afwijking (z) -> kleur. |z| 0 = groen, 1,5 = geel, >= 3 = rood, daartussen vloeiend. Geen waarde = lichtgrijs.
def dev_color(z):
    if z is None:
        return QtGui.QColor(222, 222, 222)
    # a = hoe ver op de schaal 0..1 (3 spreidingen of meer = het rood-uiteinde).
    a = min(abs(z) / 3.0, 1.0)
    if a < 0.5:
        c0, c1, tt = (60, 180, 75), (235, 200, 50), a / 0.5
    else:
        c0, c1, tt = (235, 200, 50), (225, 50, 50), (a - 0.5) / 0.5
    return QtGui.QColor(*[int(c0[i] + (c1[i] - c0[i]) * tt) for i in range(3)])


# Getal netjes tonen: geen meting = '--', grote getallen zonder decimalen, kleine met 3 cijfers.
def fmt(v):
    if v is None:
        return "--"
    return "%.0f" % v if abs(v) >= 100 else "%.3g" % v


SFX_FILES = {"lie": "LieSFX.mp3", "true": "TrueSFX.mp3"}


def play_sfx(kind):
    """Speelt LieSFX.mp3 / TrueSFX.mp3 (naast dit script) af via macOS 'afplay'. Geeft een foutmelding of ""."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), SFX_FILES[kind])
    if not os.path.exists(path):
        return "Geluidsbestand ontbreekt: " + path
    if sys.platform != "darwin":
        return "Geluid afspelen werkt alleen op macOS."
    try:
        subprocess.Popen(["afplay", path])
        return ""
    except Exception as e:
        return str(e)


class Meter(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumHeight(62)
        self.score, self.text = None, ""

    def set_score(self, score, text):
        self.score, self.text = score, text
        self.update()

    def paintEvent(self, ev):
        p = QtGui.QPainter(self)
        w = self.width()
        bar = QtCore.QRectF(8, 8, w - 16, 18)
        # De meter: een groen-geel-rood verloop. Heeft de laatste vraag een score, dan staat er een streepje op
        # score/3 van de balk; heeft hij die niet, dan ligt er een lichtgrijze sluier over (= nog geen uitslag).
        grad = QtGui.QLinearGradient(bar.left(), 0, bar.right(), 0)
        grad.setColorAt(0.0, QtGui.QColor(60, 180, 75))
        grad.setColorAt(0.5, QtGui.QColor(235, 200, 50))
        grad.setColorAt(1.0, QtGui.QColor(225, 50, 50))
        p.setPen(QtCore.Qt.PenStyle.NoPen)
        p.setBrush(QtGui.QBrush(grad))
        p.drawRoundedRect(bar, 4, 4)
        if self.score is None:
            p.setBrush(QtGui.QColor(235, 235, 235, 225))
            p.drawRoundedRect(bar, 4, 4)
        else:
            x = bar.left() + bar.width() * min(self.score / 3.0, 1.0)
            p.setPen(QtGui.QPen(QtGui.QColor(30, 30, 30), 3))
            p.drawLine(int(x), 3, int(x), 31)
        p.setPen(QtGui.QColor(70, 70, 70))
        fm = p.fontMetrics()
        p.drawText(8, 46, "zoals controle")
        right = "sterk afwijkend"
        p.drawText(int(w - 8 - fm.horizontalAdvance(right)), 46, right)
        if self.text:
            p.drawText(8, 60, self.text)


# Venster met een vinkje per meting (gegroepeerd per sectie). Uitgezet = verborgen in de grafieken en niet
# meegeteld in de totaalscore, maar de data wordt ALTIJD opgeslagen, dus achteraf kun je nog alles analyseren.
class SettingsDialog(QtWidgets.QDialog):
    def __init__(self, parent, enabled):
        super().__init__(parent)
        self.setWindowTitle("Instellingen: metingen aan/uit")
        self.resize(460, 640)
        self.boxes = {}
        lay = QtWidgets.QVBoxLayout(self)
        lbl = QtWidgets.QLabel("Uitgezette metingen worden verborgen en tellen niet mee in de totaalscore. "
                               "Ze worden WEL altijd gemeten en opgeslagen.\nDeze keuze geldt tot je het programma sluit. "
                               "Wil je iets standaard uit? Zet het op False in AAN_BIJ_START bovenin het script.")
        lbl.setWordWrap(True)
        lay.addWidget(lbl)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QtWidgets.QWidget()
        il = QtWidgets.QVBoxLayout(inner)
        for sec in SECTIES:
            head = QtWidgets.QLabel("<b>%s</b>" % sec)
            il.addWidget(head)
            for m in METINGEN:
                if m[2] == sec:
                    cb = QtWidgets.QCheckBox(m[1])
                    cb.setChecked(m[0] in enabled)
                    il.addWidget(cb)
                    self.boxes[m[0]] = cb
        il.addStretch(1)
        scroll.setWidget(inner)
        lay.addWidget(scroll)
        row = QtWidgets.QHBoxLayout()
        for text, state in (("Alles aan", True), ("Alles uit", False)):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(lambda _=False, s=state: [c.setChecked(s) for c in self.boxes.values()])
            row.addWidget(b)
        lay.addLayout(row)
        row_b = QtWidgets.QHBoxLayout()
        for text, bron in (("Alleen stem", "audio"), ("Alleen video", "video")):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(lambda _=False, s_=bron: [c.setChecked(METING[k]["bron"] == s_) for k, c in self.boxes.items()])
            row_b.addWidget(b)
        lay.addLayout(row_b)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok |
                                        QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def result_set(self):
        return {k for k, cb in self.boxes.items() if cb.isChecked()}


# Laadt welke metingen aan staan. Metingen die nieuw zijn sinds de laatste keer opslaan ('bekend')
# staan standaard aan, zodat een update niet stilletjes nieuwe metingen verbergt.
# ======================================================================
# 17b. POLYGRAAF-GRAFIEK (alle metingen onder elkaar in één grafiek)
# ----------------------------------------------------------------------
# WAT:    Eén grafiek met voor elke meting een eigen "baan" (lane), net als een polygraaf-schrijver:
#         alle lijnen delen dezelfde tijd-as. Links de afkorting, rechts de waarde (op de plek van
#         je muis, anders de nieuwste). Wijs je een lijn aan, dan staat er een label met de volledige
#         naam, de exacte waarde en de tijd. De hele achtergrond krijgt een lichte kleur zolang een
#         vraag loopt (oranje = relevant, blauw = irrelevant, paars = controle); het antwoordvenster
#         is iets sterker gekleurd.
# WAAROM: Zo zie je in één oogopslag wat er tegelijk gebeurt. Elke baan schaalt zichzelf (de y-as
#         past zich aan het zichtbare stuk aan), zodat ook een heel hoge of lage waarde (bijv. een
#         piano) altijd in beeld blijft.
# HOE:    - muiswiel / twee vingers omhoog-omlaag = in- en uitzoomen (tijd), twee vingers opzij of
#           slepen = door de tijd scrollen. Live volgt de grafiek "nu" tot je wegscrolt; knop
#           "Live" brengt je terug.
#         - Dezelfde grafiek wordt gebruikt om een opgeslagen sessie terug te kijken:
#               python leugendetector3000.py --bekijk logs/sessie_XXX
#         - De rekenkundige delen (schaal per baan, uitdunnen, vraagvlakken, CSV lezen) staan los van
#           Qt, zodat ze apart te testen zijn.
# ======================================================================

POLY_ABBR = {
    "ear": "OOG", "pupil": "PUP", "blink": "KNIP", "gaze_h": "BL-H", "gaze_v": "BL-V", "gaze_chg": "BL-W",
    "brow": "WEN", "frown": "FRO", "lipc": "LIP", "smile": "GLI", "head_off": "HFD",
    "f0": "F0", "db": "VOL", "alpha": "ALF", "hnr": "HNR", "jitter": "JIT", "shimmer": "SHI", "rate": "SPR",
    "yaw": "H-LR", "pitch": "H-OO", "roll": "H-SC", "shift_v": "SCH", "shift": "VER", "fidget": "FRI",
    "fidget_on": "FR%", "hand_move": "HND", "hand_face": "H-GZ", "breath": "ADE", "breath_rate": "ADF",
    "hr": "HRT", "redness": "ROOD", "hr_ext": "HR-X", "spo2_ext": "SPO2", "bp_sys": "BD-B", "bp_dia": "BD-O", "gsr": "GSR",
}
# Klassieke polygraaf: precies deze drie banen (extra tabblad). Hartslag = de continue camera-schatting (rPPG);
# huidgeleiding en bloeddruk (boven) zijn de met de hand ingevoerde metingen (stippen met een lijntje ertussen).
KLASSIEK_KEYS = ["hr", "gsr", "bp_sys"]
POLY_COL = {"OGEN": (31, 100, 200), "GEZICHT": (0, 140, 150), "STEM": (25, 150, 70), "GEDRAG": (140, 60, 170),
            "ADEMHALING": (185, 135, 0), "HARTSLAG": (205, 40, 40), "EXTERN": (120, 80, 40)}
POLY_QUALITY = {"pupil": ("pupil_q", PUPIL_Q_COMPARE)}   # meting -> (zekerheids-serie, drempel): eronder half doorzichtig
POLY_MAXPTS = 1500            # maximaal aantal punten per lijn dat getekend wordt
POLY_TINT_ALPHA, POLY_ANSWER_ALPHA = 26, 30   # achtergrondkleur per vraag (0-255): vraag / extra voor antwoordvenster
POLY_HISTORY_S = 900          # live: zoveel seconden terugscrollen/uitzoomen (bewaard in het geheugen)


def poly_keys(enabled):
    """Welke metingen een baan krijgen, in de volgorde van de secties."""
    return [m[0] for m in METINGEN if m[5] in ("lijn", "event", "state", "punt") and m[4] != "single" and m[0] in enabled]


# Wie 30 minuten inzoomt heeft honderdduizenden punten; tekenen kan prima met ~1500. Per blokje bewaren
# we alleen het laagste en hoogste punt (in tijdsvolgorde), zodat pieken zichtbaar blijven en de vorm klopt.
def decimate(x, y, maxn=POLY_MAXPTS):
    """Dunt een lijn uit tot hooguit ~maxn punten (min en max per blokje, zodat pieken blijven; gaten blijven gaten)."""
    n = len(x)
    if n <= maxn:
        return x, y
    step = int(np.ceil(n / (maxn / 2.0)))
    p = (-n) % step
    xp = np.concatenate([x, np.full(p, x[-1])]).reshape(-1, step)
    yp = np.concatenate([y, np.full(p, np.nan)]).reshape(-1, step)
    fin = np.isfinite(yp)
    i_lo = np.argmin(np.where(fin, yp, np.inf), axis=1)
    i_hi = np.argmax(np.where(fin, yp, -np.inf), axis=1)
    r = np.arange(len(xp))
    t_lo, t_hi, v_lo, v_hi = xp[r, i_lo], xp[r, i_hi], yp[r, i_lo], yp[r, i_hi]
    first = t_lo <= t_hi
    ox, oy = np.empty(2 * len(r)), np.empty(2 * len(r))
    ox[0::2], ox[1::2] = np.where(first, t_lo, t_hi), np.where(first, t_hi, t_lo)
    oy[0::2], oy[1::2] = np.where(first, v_lo, v_hi), np.where(first, v_hi, v_lo)
    return ox, oy


class LaneScaler:
    """Houdt per baan een zichzelf aanpassend bereik (lo, hi) bij, zodat de lijn altijd mooi in de baan past.
    Neemt het bereik van de zichtbare data (2e t/m 98e percentiel) met marge; verandert geleidelijk (geen gesprong)."""

    def __init__(self, min_span):
        self.min_span, self.lo, self.hi = float(min_span), None, None

    def update(self, y, smooth=0.35):
        v = y[np.isfinite(y)] if y is not None and len(y) else np.array([])
        if len(v) >= 1:
            if len(np.unique(np.round(v, 6))) <= 3:                # aan/uit-signalen: echt min..max
                lo, hi = float(v.min()), float(v.max())
                span = hi - lo if hi - lo > 1e-9 else 1.0
            else:
                lo, hi = (float(p) for p in np.percentile(v, (2, 98)))
                # Kleine variaties worden niet opgeblazen tot een enorme golf: het bereik is minstens min_span breed.
                span = max(hi - lo, self.min_span)
            mid = (hi + lo) / 2.0
            # 12% marge boven en onder, zodat de lijn de randen van de baan niet raakt.
            lo, hi = mid - span * 0.62, mid + span * 0.62           # 12% marge aan elke kant
            if self.lo is None:
                self.lo, self.hi = lo, hi
            else:
                # Geleidelijk naar het nieuwe bereik (geen gesprong als er een uitschieter in of uit beeld komt).
                self.lo += (lo - self.lo) * smooth
                self.hi += (hi - self.hi) * smooth
        elif self.lo is None:
            return 0.0, 1.0
        return self.lo, self.hi

    def to_lane(self, y, index, n):
        """Waarde -> y-coördinaat in de grafiek: baan 'index' (0 = bovenste) van 'n' banen, geklemd in de baan."""
        lo, hi = (self.lo, self.hi) if self.lo is not None else (0.0, 1.0)
        f = (np.asarray(y, dtype=float) - lo) / max(hi - lo, 1e-12)
        # Klemmen in de baan: een uitschieter mag nooit in de buurbaan terechtkomen.
        f = np.clip(f, 0.0, 1.0)
        return (n - 1 - index) + 0.06 + 0.88 * f


# Zet de markers om in tijdsblokken voor de achtergrondkleur: per vraag (van start tot volgende vraag of
# pauze) en per antwoordvenster (van 'testpersoon aan de beurt' tot afronden).
def spans_from_markers(rows, t_end):
    """Markers (t, type, a, b) -> vraagvlakken [(t0,t1,kind,id)] en antwoordvlakken [(t0,t1,id)]."""
    q, ans = [], []
    cur, ans_t = None, None
    for t, typ, a, b in rows:
        if typ == "vraag_start":
            if cur:
                q.append((cur[0], t, cur[1], cur[2]))
            if ans_t:
                ans.append((ans_t[0], t, ans_t[1]))
                ans_t = None
            try:
                qid = int(str(b).split("|")[0])
            except ValueError:
                qid = 0
            cur = (t, a, qid)
        elif typ == "pauze":
            if cur:
                q.append((cur[0], t, cur[1], cur[2]))
                cur = None
            if ans_t:
                ans.append((ans_t[0], t, ans_t[1]))
                ans_t = None
        elif typ == "beurt" and a == "testpersoon":
            ans_t = (t, cur[2] if cur else 0)
        elif typ in ("antwoord_klaar",) or (typ == "beurt" and a == "afnemer"):
            if ans_t:
                ans.append((ans_t[0], t, ans_t[1]))
                ans_t = None
    if cur:
        q.append((cur[0], t_end, cur[1], cur[2]))
    if ans_t:
        ans.append((ans_t[0], t_end, ans_t[1]))
    return q, ans


class LiveData:
    """Databron voor de live grafiek: leest de RingSeries van de Session."""
    live = True

    def __init__(self, session):
        self.s = session

    def t_end(self):
        return now()

    def t_start(self):
        return 0.0

    def get(self, key, t0, t1):
        ser = self.s.series.get(key)
        if ser is None:
            return np.array([]), np.array([])
        x, y = ser.get(t0)
        m = x <= t1
        return x[m], y[m]

    def spans(self, t0, t1):
        t = now()
        # Vraag- en beurtblokken uit de Session (die houdt ze live bij).
        segs, _ = self.s.timeline(t, POLY_HISTORY_S)
        q = []
        for kind in "RIC":
            for a, b in segs.get("q_" + kind, []):
                q.append((a, b, kind, 0))
        ans = [(a, b, 0) for a, b in segs.get("turn", [])]
        return q, ans


class FileData:
    """Databron voor terugkijken: leest video.csv, audio.csv en markers.csv van een sessiemap."""
    live = False

    def __init__(self, folder):
        self.folder = folder
        self.data, firsts, lasts = {}, [], []
        # Alle metingen uit de CSV's laden. Een lege cel wordt NaN (= gat in de lijn). video.csv gaat voor
        # audio.csv als dezelfde naam in beide staat.
        for name in ("video.csv", "audio.csv"):
            path = os.path.join(folder, name)
            if not os.path.exists(path):
                continue
            with open(path, newline="") as fh:
                rd = csv.reader(fh)
                head = next(rd, None)
                rows = list(rd) if head else []
            if not rows:
                continue
            t = np.array([float(r[0]) for r in rows])
            firsts.append(t[0])
            lasts.append(t[-1])
            for i, h in enumerate(head):
                if h in METING or h in VIDEO_EXTRA or h in ("db_raw", "speech", "voiced"):
                    v = np.full(len(rows), np.nan)
                    for j, r in enumerate(rows):
                        sv = r[i] if i < len(r) else ""
                        if sv != "":
                            try:
                                v[j] = float(sv)
                            except ValueError:
                                pass
                    if h not in self.data or name == "video.csv":
                        self.data[h] = (t, v)
        self.t_min = min(firsts) if firsts else 0.0
        self.t_max = max(lasts) if lasts else 1.0
        self.markers = []
        mpath = os.path.join(folder, "markers.csv")
        if os.path.exists(mpath):
            with open(mpath, newline="") as fh:
                rd = csv.reader(fh)
                next(rd, None)
                for r in rd:
                    try:
                        self.markers.append((float(r[0]), r[1], r[2] if len(r) > 2 else "", r[3] if len(r) > 3 else ""))
                    except (ValueError, IndexError):
                        pass
            if self.markers:
                self.t_max = max(self.t_max, self.markers[-1][0])
        # Vraagblokken en antwoordvensters uit de markers: dat geeft de achtergrondkleuren en de vragenlijst.
        self.extern = []                                   # externe metingen (extern.csv) -> grafiekbanen + tijdlijn
        epath = os.path.join(folder, "extern.csv")
        if os.path.exists(epath):
            pts = {"hr_ext": ([], []), "spo2_ext": ([], []), "bp_sys": ([], []), "bp_dia": ([], []), "gsr": ([], [])}
            with open(epath, newline="") as fh:
                for r in csv.DictReader(fh):
                    try:
                        t, kan, v1 = float(r["t"]), r["kanaal"], float(r["waarde1"])
                        v2 = float(r["waarde2"]) if r.get("waarde2") else None
                        gone = r.get("status") == "verwijderd"
                        cam = float(r["camera_hr"]) if r.get("camera_hr") else None
                    except (ValueError, KeyError):
                        continue
                    self.extern.append((t, kan, fmt_ext(kan, v1, v2), cam, gone, r.get("oorspronkelijk") or None))
                    if not gone:
                        for k, v in zip(EXT_SERIES[kan], ext_plotwaarden(kan, v1, v2)):
                            pts[k][0].append(t)
                            pts[k][1].append(v)
            for k, (xs, ys) in pts.items():
                if xs:
                    o = np.argsort(xs)
                    self.data[k] = (np.array(xs)[o], np.array(ys, dtype=float)[o])
            self.extern.sort(key=lambda r: r[0])
        self.q_spans, self.a_spans = spans_from_markers(self.markers, self.t_max)
        self.notes = {}
        for t, typ, a, b in self.markers:
            if typ == "vraag_start":
                try:
                    qid, _, note = str(b).partition("|")
                    self.notes[int(qid)] = (t, a, note)
                except ValueError:
                    pass

    def t_end(self):
        return self.t_max

    def t_start(self):
        return self.t_min

    def get(self, key, t0, t1):
        if key not in self.data:
            return np.array([]), np.array([])
        t, v = self.data[key]
        i0, i1 = np.searchsorted(t, t0), np.searchsorted(t, t1)
        return t[i0:i1], v[i0:i1]

    def spans(self, t0, t1):
        return self.q_spans, self.a_spans


# Tijd als m:ss,t (voor het hover-label).
def fmt_time(t):
    t = max(t, 0.0)
    return "%d:%04.1f" % (int(t // 60), t % 60)


class TimeAxis(pg.AxisItem):
    """Tijd-as in m:ss in plaats van losse seconden."""

    def tickStrings(self, values, scale, spacing):
        out = []
        for v in values:
            v = max(v, 0.0)
            out.append("%d:%02d" % (int(v // 60), int(round(v)) % 60) if spacing >= 1 else "%d:%04.1f" % (int(v // 60), v % 60))
        return out


class LaneAxis(pg.AxisItem):
    """As met zelfgekozen teksten bij de banen (afkortingen links, waarden rechts)."""

    def __init__(self, orientation):
        super().__init__(orientation)
        self.labels = []

    def set_labels(self, labels):
        self.labels = labels
        self.setTicks([[(len(labels) - 1 - i + 0.5, txt) for i, txt in enumerate(labels)]])


class PolyViewBox(pg.ViewBox):
    """ViewBox waarbij het muiswiel de tijd in/uit zoomt en horizontaal scrollen door de tijd gaat."""

    def __init__(self, chart):
        super().__init__()
        self.chart = chart

    def wheelEvent(self, ev, axis=None):
        try:
            d = float(ev.delta())
        except Exception:
            ev.ignore()
            return
        horizontal = False
        try:
            horizontal = ev.orientation() == QtCore.Qt.Orientation.Horizontal
        except Exception:
            pass
        try:
            horizontal = horizontal or bool(ev.modifiers() & QtCore.Qt.KeyboardModifier.ShiftModifier)
        except Exception:
            pass
        x0, x1 = self.chart.target if self.chart.target else self.viewRange()[0]
        if horizontal:
            dx = d / 120.0 * (x1 - x0) * 0.1
            self.chart.set_x(x0 - dx, x1 - dx, user=True)      # scrollen: meteen, trackpad geeft al vloeiende stapjes
        else:
            # Zoomfactor per wieltik; een trackpad stuurt veel kleine delta's, dus het zoomen is evenredig en vloeiend.
            sc = 0.8 ** (d / 120.0)
            # Zoomen rond de muis (terugkijken) of rond 'nu' (live meekijken: het rechteruiteinde blijft staan).
            c = x1 if (self.chart.follow and self.chart.data.live) else self.mapSceneToView(ev.scenePos()).x()
            self.chart.set_x(c - (c - x0) * sc, c + (x1 - c) * sc, user=True, animate=True)
        ev.accept()


class PolyChart(QtWidgets.QWidget):
    """De polygraaf-grafiek zelf. 'data' is een LiveData of FileData."""

    def __init__(self, data, enabled, width_s=10.0, fixed_keys=None):
        super().__init__()
        self.data, self.enabled, self.width_s = data, set(enabled), float(width_s)
        # fixed_keys = vaste lijst banen (bijv. de klassieke polygraaf met 3 lijnen); dan telt 'enabled' niet.
        self.fixed_keys = list(fixed_keys) if fixed_keys else None
        # follow = live meeschuiven met 'nu'. scalers = per meting de zelfaanpassende schaal. keys = welke banen.
        # curves = de lijnen; bands/texts = gekleurde vraagvlakken met hun label; seps = streepjes tussen banen.
        self.follow, self.scalers, self.keys = bool(data.live), {}, []
        self.curves, self.curves_lo, self.bands, self.texts, self.seps = {}, {}, [], [], []
        self.hover_t, self._busy, self.range_cb = None, False, None
        self.target, self._frame = None, 0
        self.anim = QtCore.QTimer(self)
        self.anim.setInterval(16)
        self.anim.timeout.connect(self._anim_step)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        bar = QtWidgets.QHBoxLayout()
        self.btn_live = QtWidgets.QPushButton("Live volgen")
        self.btn_live.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self.btn_live.clicked.connect(self.go_live)
        self.btn_live.setVisible(data.live)
        bar.addWidget(self.btn_live)
        bar.addWidget(QtWidgets.QLabel("Tijdvenster:"))
        for sec in (10, 30, 60, 180, 600):
            b = QtWidgets.QPushButton(("%d s" % sec) if sec < 60 else ("%d min" % (sec // 60)))
            b.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
            b.clicked.connect(lambda _=False, s=sec: self.set_width(s))
            bar.addWidget(b)
        self.lbl = QtWidgets.QLabel("wiel/2 vingers = zoomen, slepen of opzij vegen = scrollen")
        self.lbl.setStyleSheet("color:#666;")
        bar.addWidget(self.lbl, 1)
        lay.addLayout(bar)
        self.ax_l, self.ax_r = LaneAxis("left"), LaneAxis("right")
        self.vb = PolyViewBox(self)
        self.pw = pg.PlotWidget(viewBox=self.vb, axisItems={"left": self.ax_l, "right": self.ax_r, "bottom": TimeAxis("bottom")})
        self.pw.showAxis("right")
        self.pw.hideButtons()
        self.pw.setMenuEnabled(False)
        self.vb.setMouseEnabled(x=True, y=False)
        self.vb.setLimits(minXRange=1.0)
        self.pw.showGrid(x=True, y=False, alpha=0.25)
        self.ax_l.setWidth(52)
        self.ax_r.setWidth(78)
        self.pw.setLabel("bottom", "tijd (m:ss sinds start)")
        lay.addWidget(self.pw, 1)
        self.vline = pg.InfiniteLine(angle=90, pen=pg.mkPen((60, 60, 60, 160), width=1))
        self.vline.setZValue(50)
        self.vline.setVisible(False)
        self.pw.addItem(self.vline, ignoreBounds=True)
        self.tip = pg.TextItem("", color=(20, 20, 20), fill=pg.mkBrush(255, 255, 225, 235), border=pg.mkPen(120, 120, 120),
                               anchor=(0, 1))
        self.tip.setZValue(60)
        self.tip.setVisible(False)
        self.pw.addItem(self.tip, ignoreBounds=True)
        # Hover: bij elke muisbeweging het label en de waarden rechts bijwerken.
        self.pw.scene().sigMouseMoved.connect(self._mouse_moved)
        # Als de gebruiker zelf sleept: niet meer 'live volgen' (tot de knop Live volgen).
        self.vb.sigRangeChangedManually.connect(self._manual)
        self.set_enabled(enabled)
        t1 = data.t_end()
        self.set_x(t1 - self.width_s, t1)

    # ---- instellen ----------------------------------------------------------------------
    def set_enabled(self, enabled):
        self.enabled = set(enabled)
        for c in list(self.curves.values()) + list(self.curves_lo.values()):
            self.pw.removeItem(c)
        for s in self.seps:
            self.pw.removeItem(s)
        # Banen opnieuw opbouwen (bij het aan/uitzetten van metingen): elke meting = één lijn met de kleur van zijn sectie.
        self.curves, self.curves_lo, self.seps = {}, {}, []
        self.keys = list(self.fixed_keys) if self.fixed_keys else poly_keys(self.enabled)
        n = max(len(self.keys), 1)
        for i, k in enumerate(self.keys):
            if k not in self.scalers:
                self.scalers[k] = LaneScaler(max(METING[k]["scale"] * 4.0, 1e-6))
            sec = METING[k]["sec"]
            if METING[k]["plot"] == "punt":             # losse invoeren: stippen met een dun lijntje ertussen
                col = POLY_COL[sec]
                c = pg.PlotDataItem(pen=pg.mkPen(col, width=1.2), symbol="o", symbolSize=7, symbolBrush=pg.mkBrush(col),
                                    symbolPen=pg.mkPen(None), connect="finite")
            else:
                c = pg.PlotCurveItem(pen=pg.mkPen(POLY_COL[sec], width=1.5), connect="finite")
            c.setZValue(10)
            self.pw.addItem(c)
            self.curves[k] = c
            if k in POLY_QUALITY:                       # tweede lijn voor de onzekere stukken: zelfde kleur, half doorzichtig
                col = POLY_COL[sec]
                lo = pg.PlotCurveItem(pen=pg.mkPen((col[0], col[1], col[2], 70), width=1.5), connect="finite")
                lo.setZValue(9)
                self.pw.addItem(lo)
                self.curves_lo[k] = lo
        for i in range(n + 1):
            ln = pg.InfiniteLine(pos=i, angle=0, pen=pg.mkPen((190, 190, 190), width=1))
            ln.setZValue(1)
            self.pw.addItem(ln, ignoreBounds=True)
            self.seps.append(ln)
        # De y-as is puur 'baannummer': 0..n. De echte waarden staan niet op een as maar in de labels aan de rechterkant.
        self.vb.setYRange(0, n, padding=0)
        self.vb.setLimits(yMin=0, yMax=n)
        self.ax_l.set_labels([POLY_ABBR.get(k, k) for k in self.keys])
        self.ax_r.set_labels([""] * len(self.keys))

    def set_width(self, sec):
        x0, x1 = self.target if self.target else self.vb.viewRange()[0]
        if self.data.live and self.follow:
            x1 = self.data.t_end()
            self.set_x(x1 - sec, x1, animate=True)
        else:
            c = (x0 + x1) / 2.0
            self.set_x(c - sec / 2.0, c + sec / 2.0, user=True, animate=True)

    # Houdt het tijdvenster binnen de data (niet voor het begin, niet voorbij 'nu') en minstens 1 s breed.
    def _clamp(self, x0, x1):
        w = max(x1 - x0, 1.0)
        lo = self.data.t_start()
        hi = self.data.t_end() + (0.0 if self.data.live else 0.5)
        if not self.data.live:
            w = min(w, max(hi - lo, 1.0))
            if x0 < lo:
                x0, x1 = lo, lo + w
        if x1 > hi:
            x0, x1 = hi - w, hi
        return x0, x0 + w

    def set_x(self, x0, x1, user=False, animate=False):
        """Zet het tijdvenster. animate=True: glijdt er zacht naartoe (zoomen), anders meteen (scrollen)."""
        x0, x1 = self._clamp(x0, x1)
        self.width_s = x1 - x0
        if user and self.data.live:
            hi = self.data.t_end()
            self.follow = (hi - x1) < max(0.5, 0.02 * self.width_s)
            self.btn_live.setText("Live volgen (aan)" if self.follow else "Live volgen")
        if animate:
            self.target = (x0, x1)
            if not self.anim.isActive():
                self._frame = 0
                self.anim.start()
            return
        self.target = None
        self._apply(x0, x1)

    def _apply(self, x0, x1, refresh=True):
        self._busy = True
        self.vb.setXRange(x0, x1, padding=0)
        self._busy = False
        if refresh:
            self.refresh()
        if self.range_cb:
            self.range_cb(x0, x1)

    def _anim_step(self):
        """Eén stapje (60x per seconde) naar het doelvenster: de breedte verandert exponentieel, dus soepel."""
        if self.target is None:
            self.anim.stop()
            return
        tx0, tx1 = self.target
        if self.follow and self.data.live:
            tx1 = self.data.t_end()
            tx0 = tx1 - self.width_s
        cx0, cx1 = self.vb.viewRange()[0]
        cw, tw = max(cx1 - cx0, 1e-6), max(tx1 - tx0, 1e-6)
        cc, tc = (cx0 + cx1) / 2.0, (tx0 + tx1) / 2.0
        k = 0.22
        if abs(tw / cw - 1.0) < 0.004 and abs(tc - cc) < 0.004 * tw:
            self.target = None
            self.anim.stop()
            self._apply(tx0, tx1)
            return
        # Breedte verandert exponentieel (een vaste fractie van het resterende verschil per stapje), het midden
        # lineair: dat voelt als soepel in- en uitzoomen. Elke 3e stap wordt ook de data opnieuw uitgedund, de rest is alleen schalen.
        nw = cw * (tw / cw) ** k
        nc = cc + (tc - cc) * k
        self._frame += 1
        self._apply(nc - nw / 2.0, nc + nw / 2.0, refresh=(self._frame % 3 == 0))

    def _manual(self, *a):
        if self._busy:
            return
        x0, x1 = self.vb.viewRange()[0]
        self.set_x(x0, x1, user=True)

    def go_live(self):
        self.follow = True
        self.btn_live.setText("Live volgen (aan)")
        t1 = self.data.t_end()
        self.set_x(t1 - self.width_s, t1, animate=True)

    # ---- tekenen ------------------------------------------------------------------------
    def tick(self):
        """Live: elke 100 ms aanroepen."""
        if self.follow and self.data.live and self.target is None:
            t1 = self.data.t_end()
            self._busy = True
            self.vb.setXRange(t1 - self.width_s, t1, padding=0)
            self._busy = False
        self.refresh()

    def _view_data(self, k, x0, x1):
        pad = (x1 - x0) * 0.02
        x, y = self.data.get(k, x0 - pad, x1 + pad)
        return x, y

    def refresh(self):
        x0, x1 = self.vb.viewRange()[0]
        n = max(len(self.keys), 1)
        for i, k in enumerate(self.keys):
            x, y = self._view_data(k, x0, x1)
            sc = self.scalers[k]
            # De schaal van de baan volgt alleen wat NU zichtbaar is (ook als je uitzoomt of terugscrollt).
            sc.update(y[(x >= x0) & (x <= x1)] if len(x) else y)
            xd, yd = decimate(x, y)
            ly = sc.to_lane(yd, i, n)
            if k in POLY_QUALITY:
                self._set_with_quality(k, xd, ly, x0, x1)
            else:
                self.curves[k].setData(xd, ly)
        self._update_bands(x0, x1)
        self._update_value_labels(x0, x1)

    # Achtergrondkleuren: een licht vlak per vraag en een iets sterker vlak voor het antwoordvenster.
    # Max. 60 vlakken; de objecten worden hergebruikt (er komen er hooguit bij, ze worden nooit weggegooid).
    def _set_with_quality(self, k, xd, ly, x0, x1):
        """Tekent een lijn in twee delen: zeker (volle kleur) en onzeker (half doorzichtig). De onzekere lijn
        krijgt ook de buurpunten van de zekere, zodat beide delen aan elkaar aansluiten."""
        qkey, thr = POLY_QUALITY[k]
        xq, yq = self._view_data(qkey, x0, x1)
        if len(xq) < 2 or len(xd) == 0:                 # geen zekerheidsdata (bijv. oude sessie): gewoon vol tekenen
            self.curves[k].setData(xd, ly)
            self.curves_lo[k].setData([], [])
            return
        q = np.interp(xd, xq, np.nan_to_num(yq, nan=0.0))
        low = q < thr
        edge = low | np.roll(low, 1) | np.roll(low, -1)
        self.curves[k].setData(xd, np.where(~low, ly, np.nan))
        self.curves_lo[k].setData(xd, np.where(edge, ly, np.nan))

    def _update_bands(self, x0, x1):
        q, ans = self.data.spans(x0, x1)
        items = []
        for a, b, kind, qid in q:
            if b >= x0 and a <= x1:
                items.append((a, b, KIND_COL[kind], POLY_TINT_ALPHA, ("#%d " % qid if qid else "") + KIND_NAME[kind]))
        for a, b, qid in ans:
            if b >= x0 and a <= x1:
                col = (60, 60, 60)
                for qa, qb, kind, _ in q:
                    if qa <= a < qb:
                        col = KIND_COL[kind]
                items.append((a, b, col, POLY_ANSWER_ALPHA, ""))
        items = items[-60:]
        while len(self.bands) < len(items):
            r = pg.LinearRegionItem(values=(0, 1), movable=False, orientation="vertical")
            for ln in r.lines:
                ln.setPen(pg.mkPen(None))
            r.setZValue(0)
            self.pw.addItem(r, ignoreBounds=True)
            self.bands.append(r)
            tx = pg.TextItem("", color=(70, 70, 70), anchor=(0, 0))
            tx.setZValue(5)
            self.pw.addItem(tx, ignoreBounds=True)
            self.texts.append(tx)
        n = max(len(self.keys), 1)
        for j, r in enumerate(self.bands):
            if j < len(items):
                a, b, col, al, label = items[j]
                r.setRegion((a, b))
                r.setBrush(pg.mkBrush(col[0], col[1], col[2], al))
                r.setVisible(True)
                tx = self.texts[j]
                tx.setText(label)
                tx.setPos(max(a, x0), n)
                tx.setVisible(bool(label))
            else:
                r.setVisible(False)
                self.texts[j].setVisible(False)

    # Waarde van baan k op tijdstip t: het dichtstbijzijnde punt, en bij een gat een paar punten verder kijken.
    def lane_value_at(self, k, t):
        x0, x1 = self.vb.viewRange()[0]
        x, y = self._view_data(k, x0, x1)
        if not len(x):
            return None, None
        if METING[k]["plot"] == "punt":                  # losse invoeren: de laatste invoer op of vóór dit moment
            ok = np.isfinite(y) & (x <= t)
            if not ok.any():
                return None, None
            j = int(np.where(ok)[0][-1])
            return float(x[j]), float(y[j])
        j = int(np.clip(np.searchsorted(x, t), 0, len(x) - 1))
        if j > 0 and abs(x[j - 1] - t) < abs(x[j] - t):
            j -= 1
        for d in (0, 1, -1, 2, -2, 3, -3):               # naast een gat in de meting? kijk een paar punten verder
            jj = j + d
            if 0 <= jj < len(x) and np.isfinite(y[jj]) and abs(x[jj] - t) < 0.5:
                return float(x[jj]), float(y[jj])
        return None, None

    # De labels rechts: waarde onder de muis, of (zonder muis) de nieuwste zichtbare waarde.
    def _update_value_labels(self, x0, x1):
        labels = []
        for k in self.keys:
            if self.hover_t is not None:
                _, v = self.lane_value_at(k, self.hover_t)
            else:
                x, y = self._view_data(k, x0, x1)
                ok = np.isfinite(y)
                v = float(y[ok][-1]) if ok.any() else None
            labels.append(fmt(v))
        self.ax_r.set_labels(labels)

    def _mouse_moved(self, pos):
        if not self.vb.sceneBoundingRect().contains(pos) or not self.keys:
            self.hover_t = None
            self.vline.setVisible(False)
            self.tip.setVisible(False)
            return
        p = self.vb.mapSceneToView(pos)
        n = len(self.keys)
        # Welke baan zit onder de muis? Baan 0 staat bovenaan, dus omgekeerd tellen vanaf de bovenkant.
        lane = int(np.clip(n - 1 - np.floor(p.y()), 0, n - 1))
        k = self.keys[lane]
        self.hover_t = p.x()
        self.vline.setPos(p.x())
        self.vline.setVisible(True)
        tt, v = self.lane_value_at(k, p.x())
        m = METING[k]
        txt = "%s [%s]\n%s   %s" % (m["label"], POLY_ABBR.get(k, k), "geen meting" if v is None else fmt(v), fmt_time(p.x()))
        if k in POLY_QUALITY:
            qk, thr = POLY_QUALITY[k]
            _, qv = self.lane_value_at(qk, p.x())
            txt += "\nzekerheid %s%s" % (fmt(qv), " (laag: half doorzichtig)" if qv is not None and qv < thr else "")
        self.tip.setText(txt)
        self.tip.setPos(p.x(), p.y())
        self.tip.setVisible(True)
        x0, x1 = self.vb.viewRange()[0]
        self._update_value_labels(x0, x1)


# ======================================================================
# 17c. TIJDLIJN (logboek met tijdstippen)
# ----------------------------------------------------------------------
# WAT:    Een lijst in de vorm   [mm:ss,xx] Controlevraag 1 start   met alles wat er gebeurt:
#         vraag start, testpersoon begint, spraak begint/eindigt (reactietijd), antwoord klaar, pauze,
#         vraag genegeerd, geluidseffecten, referentie-hartslag, opnames. Optioneel ook elke
#         knipper, blikverandering en verzitting.
# WAAROM: Zo kun je zonder grafiek zien wanneer wat gebeurde, en bij terugkijken klik je een regel
#         aan om naar dat moment te springen. Bij afsluiten komt dezelfde lijst in tijdlijn.txt.
# HOE:    timeline_lines() maakt de regels uit de markers (live uit het geheugen, bij terugkijken
#         uit markers.csv). De nummering telt per vraagsoort (Controlevraag 1, 2, ...; Relevante vraag 1, ...).
# ======================================================================

KIND_WORD = {"R": "Relevante vraag", "I": "Irrelevante vraag", "C": "Controlevraag"}
EVENT_TEXT = {"blink": "Knipperen", "gaze_chg": "Blikverandering", "shift": "Verzitten"}


def fmt_stamp(t):
    """[mm:ss,xx] met komma, zoals gevraagd."""
    t = max(float(t), 0.0)
    return ("[%02d:%05.2f]" % (int(t // 60), t % 60)).replace(".", ",")


def _nl(x):
    return str(x).replace(".", ",")


# Eén doorlopende pas over de markers; telt per vraagsoort mee (Controlevraag 1, 2, ...) en onthoudt per
# vraagnummer welke soort/nummer dat was, zodat latere regels ('antwoord klaar') de juiste naam krijgen.
def timeline_lines(marks, events=False, extern=None):
    """markers [(t, type, a, b)] -> [(t, tekst, vraagsoort of None)]."""
    out, count, info = [], {"R": 0, "I": 0, "C": 0}, {}
    for t, typ, a, b in marks:
        a, b = str(a), str(b)
        if typ == "vraag_start":
            qid, _, note = b.partition("|")
            count[a] = count.get(a, 0) + 1
            info[qid] = (a, count[a])
            txt = "%s %d start" % (KIND_WORD.get(a, a), count[a])
            out.append((t, txt + (': "%s"' % note if note else ""), a))
            continue
        qid = b if typ in ("reactietijd", "reactie_einde") else a
        kind, n = info.get(qid, (None, 0))
        name = "%s %d" % (KIND_WORD[kind], n) if kind else "Vraag"
        if typ == "beurt" and a == "testpersoon":
            kind, n = info.get(b, (None, 0))
            out.append((t, "%s: testpersoon is aan de beurt (antwoordvenster start)" % ("%s %d" % (KIND_WORD[kind], n) if kind else "Vraag"), kind))
        elif typ == "reactietijd":
            out.append((t, "%s: spraak begint (reactietijd %s s)" % (name, _nl(a)), kind))
        elif typ == "reactie_einde":
            out.append((t, "%s: spraak eindigt (reactie %s s lang)" % (name, _nl(a)), kind))
        elif typ == "antwoord_klaar":
            out.append((t, "%s: antwoord klaar (venster %s s)" % (name, _nl(b)), kind))
        elif typ == "pauze":
            out.append((t, "Pauze", None))
        elif typ in ("vraag_genegeerd", "vraag_hersteld"):
            out.append((t, "%s: %s" % (name, "genegeerd" if typ == "vraag_genegeerd" else "weer meegeteld"), kind))
        elif typ == "geluid":
            out.append((t, "Geluidseffect: %s" % ("leugen" if a == "lie" else "waar"), None))
        elif typ == "ref_bpm":
            out.append((t, "Referentie-hartslag %s bpm (schatting %s)" % (a, b or "--"), None))
        elif typ == "kalibratie_start":
            out.append((t, "Kalibratie start", None))
        elif typ == "audio_opname_start":
            out.append((t, "Audio-opname gestart (%s)" % a, None))
        elif typ == "video_opname_start":
            out.append((t, "Video-opname gestart (%s)" % a, None))
        elif events and typ in EVENT_TEXT:
            out.append((t, EVENT_TEXT[typ], None))
    for t, kan, text, cam, gone, orig in (extern or []):           # externe metingen (niet de verwijderde)
        if gone:
            continue
        txt = "%s: %s" % (EXT_KANALEN[kan][0], text)
        if kan == "hr" and cam is not None:
            txt += " (camera-schatting %.0f)" % cam
        if orig:
            txt += " [gewijzigd, was %s]" % orig
        out.append((t, txt, None))
    out.sort(key=lambda r: r[0])                                   # stabiel: markers blijven in hun volgorde
    return out


class TimelineList(QtWidgets.QWidget):
    """Lijst met de tijdlijnregels. click_cb(t) wordt aangeroepen als je een regel aanklikt."""

    def __init__(self, click_cb=None):
        super().__init__()
        self.click_cb, self.marks, self.extern, self._sig = click_cb, [], [], None
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.cb = QtWidgets.QCheckBox("Ook knipperen, blikverandering en verzitten tonen")
        self.cb.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self.cb.toggled.connect(lambda _=False: self.rebuild())
        lay.addWidget(self.cb)
        self.list = QtWidgets.QListWidget()
        self.list.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)      # anders pakt Spatie de lijst
        self.list.setFont(QtGui.QFont("Menlo", 12))
        self.list.itemClicked.connect(self._clicked)
        lay.addWidget(self.list, 1)

    def set_marks(self, marks, extern=None):
        extern = extern or []
        sig = (len(marks), self.cb.isChecked(), tuple(extern))
        if sig != self._sig:
            self.marks, self.extern = marks, extern
            self.rebuild()

    # Bouwt de lijst opnieuw uit de markers. Staat de scrollbalk onderaan, dan blijft hij daar (live meelezen);
    # scrolde je omhoog, dan verspringt je leesplek niet.
    def rebuild(self):
        self._sig = (len(self.marks), self.cb.isChecked(), tuple(self.extern))
        bar = self.list.verticalScrollBar()
        at_end = bar.value() >= bar.maximum() - 2
        self.list.clear()
        for t, text, kind in timeline_lines(self.marks, self.cb.isChecked(), self.extern):
            item = QtWidgets.QListWidgetItem("%s %s" % (fmt_stamp(t), text))
            item.setData(QtCore.Qt.ItemDataRole.UserRole, float(t))
            if kind in KIND_COL:                                  # lichte kleur van de vraagsoort
                c = KIND_COL[kind]
                item.setBackground(QtGui.QBrush(QtGui.QColor(c[0], c[1], c[2], 45)))
            self.list.addItem(item)
        if at_end:
            self.list.scrollToBottom()

    def _clicked(self, item):
        if self.click_cb:
            self.click_cb(item.data(QtCore.Qt.ItemDataRole.UserRole))


def write_timeline_file(path, marks, extern=None):
    try:
        with open(path, "w") as fh:
            for t, text, _ in timeline_lines(marks, events=False, extern=extern):
                fh.write("%s %s\n" % (fmt_stamp(t), text))
    except Exception:
        pass


# ======================================================================
# 18. HET HOOFDVENSTER (opbouw)
# ----------------------------------------------------------------------
# WAT:    Links: camerabeeld met mesh, close-up van de ogen, afwijkingsmeter, status en
#         knoppen. Rechts vijf tabbladen:
#           Tijdlijn   : logboek  [mm:ss,xx] Controlevraag 1 start / antwoord klaar / pauze / ... (klikbaar bij terugkijken)
#           Grafieken  : alle metingen onder elkaar in één polygraaf-grafiek (zoom/scroll, vraagkleur)
#           Stem       : spectrogram + toonhoogte
#           Resultaten : tabel per meting (controle / irrelevant / laatste vraag / afwijking) + vragenlijst
#           Vergelijken: matrix van alle metingen x alle vragen, gekleurd op afwijking, met totaalscore
# WAAROM: Eén overzicht; de afnemer bedient alles met knoppen of toetsen.
# HOE:    Een timer (10x per seconde) leest de Session en de workers uit en tekent opnieuw. De
#         zware berekeningen gebeuren in de worker-threads, het venster alleen tekenen.
# ======================================================================



# Het hoofdvenster. Opbouw: links beeld + meter + knoppen (_build_left), rechts de tabbladen. Het venster
# bevat zelf bijna geen logica: knoppen roepen de Session aan, en een timer (10x/s) leest alles uit en tekent het.
class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, session, video, mic, settings_path):
        super().__init__()
        self.session, self.video, self.mic, self.settings_path = session, video, mic, settings_path
        self.rec_n = {"video": 0, "audio": 0}
        self.tick_n, self.last_vis = 0, None
        naam = session.meta.get("naam")
        self.setWindowTitle("Leugendetector 3000%s  -  afwijking t.o.v. controlevragen" % (" [%s]" % naam if naam else ""))
        self.resize(1500, 900)
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        hl = QtWidgets.QHBoxLayout(central)
        left = QtWidgets.QWidget()
        left.setFixedWidth(500)
        hl.addWidget(left)
        self._build_left(QtWidgets.QVBoxLayout(left))
        self.tabs = QtWidgets.QTabWidget()
        hl.addWidget(self.tabs, 1)
        self._build_timeline()
        self._build_graphs()
        self._build_stem()
        self._build_results()
        self._build_shortcuts()
        self.apply_enabled()
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._tick)
        # Elke 100 ms _tick(): beeld, status en alleen het zichtbare tabblad bijwerken.
        self.timer.start(100)

    # ---- links ---------------------------------------------------------------------------
    def _btn(self, text, color=None, slot=None, h=34):
        b = QtWidgets.QPushButton(text)
        b.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)       # anders activeert Spatie de laatst geklikte knop
        # Gekleurde knop (vraagsoort-kleur) in dezelfde stijl; de kleur komt uit KIND_COL, zodat knop, tijdlijn en
        # grafiek-achtergrond dezelfde kleur per vraagsoort hebben.
        b.setMinimumHeight(h)
        if color:
            b.setStyleSheet("QPushButton{background-color:rgb(%d,%d,%d);color:white;font-weight:bold;"
                            "border-radius:4px;}QPushButton:pressed{background-color:black;}" % color)
        if slot:
            b.clicked.connect(slot)
        return b

    def _build_left(self, lay):
        self.video_label = QtWidgets.QLabel("Camera starten...")
        self.video_label.setMinimumSize(480, 300)
        # Het camerabeeld mag krimpen en groeien met het venster (Ignored); het beeld zelf wordt
        # met behoud van verhouding geschaald in _update_video.
        self.video_label.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Ignored)
        self.video_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.video_label.setStyleSheet("background:#000;")
        lay.addWidget(self.video_label, 1)
        self.eyes_label = QtWidgets.QLabel()
        self.eyes_label.setFixedHeight(104)
        self.eyes_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.eyes_label.setStyleSheet("background:#000;")
        lay.addWidget(self.eyes_label)
        self.meter = Meter()
        self.meter.setVisible(TOON_LEUGENMETER)       # standaard verborgen; vinkje "Leugenmeter" of toets G
        lay.addWidget(self.meter)
        self.status = QtWidgets.QLabel()
        self.status.setWordWrap(True)
        self.status.setMinimumHeight(110)
        self.status.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop)
        lay.addWidget(self.status)
        row = QtWidgets.QHBoxLayout()
        self.btn_q = {}
        for kind, label in (("R", "Relevant (R)"), ("I", "Irrelevant (I)"), ("C", "Controle (C)")):
            b = self._btn(label, KIND_COL[kind], lambda _=False, k=kind: self.ask(k), 40)
            self.btn_q[kind] = b
            row.addWidget(b)
        row.addWidget(self._btn("Pauze (0)", (90, 90, 90), self.pause, 40))
        lay.addLayout(row)
        self.btn_turn = self._btn("Testpersoon praat (Spatie)", (0, 140, 130), self.toggle_turn, 44)
        lay.addWidget(self.btn_turn)
        # Notitie bij de volgende vraag (bijv. de vraagtekst). Komt in de tijdlijn en in vragen.csv.
        # ClickFocus: het veld pakt pas toetsen als je erin klikt; anders zou 'r', 'i' of Spatie erin getypt worden.
        self.note = QtWidgets.QLineEdit()
        self.note.setPlaceholderText("Notitie bij volgende vraag (vraagtekst, of bijv. L/W voor leugen/waar)")
        self.note.returnPressed.connect(self.note.clearFocus)
        self.note.setFocusPolicy(QtCore.Qt.FocusPolicy.ClickFocus)   # pas actief als je erin klikt
        lay.addWidget(self.note)
        row2 = QtWidgets.QHBoxLayout()
        row2.addWidget(self._btn("Kalibreren (K)", None, self.recalibrate))
        row2.addWidget(self._btn("Instellingen", None, self.open_settings))
        row2.addWidget(self._btn("Leugen-geluid (L)", (160, 50, 50), lambda: self.sfx("lie")))
        row2.addWidget(self._btn("Waar-geluid (T)", (50, 130, 60), lambda: self.sfx("true")))
        lay.addLayout(row2)
        lay.addWidget(self._btn("Vorige vraag negeren / herstellen (X)", None, lambda: self.session.discard_last()))
        row3 = QtWidgets.QHBoxLayout()
        self.cb_video = QtWidgets.QCheckBox("Video opnemen")
        self.cb_audio = QtWidgets.QCheckBox("Audio opnemen")
        self.cb_mesh = QtWidgets.QCheckBox("Mesh (M)")
        self.cb_mesh.setChecked(True)
        self.cb_meter = QtWidgets.QCheckBox("Leugenmeter (G)")
        self.cb_meter.setChecked(TOON_LEUGENMETER)
        self.cb_meter.toggled.connect(self.meter.setVisible)
        self.cb_flip = QtWidgets.QCheckBox("Spiegelen (S)")
        self.cb_flip.setChecked(bool(self.video.flip))
        for cb in (self.cb_video, self.cb_audio, self.cb_mesh, self.cb_flip, self.cb_meter):
            cb.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
            row3.addWidget(cb)
        # Opnemen aan/uit werkt direct tijdens de sessie; elke keer aanzetten maakt een nieuw bestand.
        self.cb_video.toggled.connect(lambda on: self.toggle_rec("video", on))
        self.cb_audio.toggled.connect(lambda on: self.toggle_rec("audio", on))
        self.cb_mesh.toggled.connect(lambda on: setattr(self.video, "show_mesh", on))
        self.cb_flip.toggled.connect(self.set_flip)
        if self.mic is None:
            self.cb_audio.setEnabled(False)
        lay.addLayout(row3)
        # Externe metingen intypen (vingerklem, bloeddrukmeter). Enter in een veld of de knop "Log" slaat alle gevulde
        # velden op met de tijd van dat moment. Typ je iets onmogelijks, dan blijft het veld staan om te verbeteren.
        # De vier velden staan naast elkaar in vaste volgorde (1 hartslag, 2 SpO2, 3 bloeddruk, 4 MOhm), elk met een
        # kopje en sneltoets Ctrl+1..4 (op de Mac: Cmd+1..4) die het veld activeert. Tab gaat naar het volgende veld.
        grid = QtWidgets.QGridLayout()
        self.ext_edits = {}
        for col, (key, kop, ph) in enumerate(EXT_VELDEN):
            lab = QtWidgets.QLabel("%d  %s" % (col + 1, kop))
            lab.setStyleSheet("color:#555;")
            e = QtWidgets.QLineEdit()
            e.setPlaceholderText(ph)
            e.returnPressed.connect(self.log_extern)
            grid.addWidget(lab, 0, col)
            grid.addWidget(e, 1, col)
            self.ext_edits[key] = e
        order = [self.ext_edits[k] for k, _, _ in EXT_VELDEN]
        for a, b in zip(order, order[1:]):
            QtWidgets.QWidget.setTabOrder(a, b)
        lay.addLayout(grid)
        row4 = QtWidgets.QHBoxLayout()
        row4.addWidget(self._btn("Log (Enter)", None, self.log_extern))
        row4.addWidget(self._btn("Ongedaan", None, self.undo_extern))
        lay.addLayout(row4)
        hint = QtWidgets.QLabel("r/i/c = vraag   Spatie = beurt   0/Esc = pauze   x = vorige vraag negeren   k = kalibreren   m = mesh   s = spiegelen   g = leugenmeter   l/t = geluid   Ctrl/Cmd+1..4 = extern veld")
        hint.setStyleSheet("color:#666;")
        hint.setWordWrap(True)
        lay.addWidget(hint)

    # ---- tab: tijdlijn (logboek) ------------------------------------------------------------------
    def _build_timeline(self):
        self.tl = TimelineList()
        self.tabs.addTab(self.tl, "Tijdlijn")

    # ---- tab: grafieken (polygraaf: alles in één grafiek) --------------------------------------
    def _build_graphs(self):
        self.poly = PolyChart(LiveData(self.session), self.session.enabled)
        self.tabs.addTab(self.poly, "Grafieken")

    # ---- tab: stem --------------------------------------------------------------------------------
    def _build_stem(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        # Stem-tab: spectrogram (laatste 5 s), volume en toonhoogte onder elkaar met dezelfde tijd-as.
        self.spec_plot = pg.PlotWidget()
        self.spec_plot.setMouseEnabled(False, False)
        self.spec_plot.hideButtons()
        self.spec_plot.setLabel("left", "kHz")
        self.spec_plot.setLabel("bottom", "seconden geleden")
        self.spec_img = pg.ImageItem()
        self.spec_plot.addItem(self.spec_img)
        self.spec_rect_set = False
        self.spec_plot.setXRange(-5, 0, padding=0)
        cm = None
        # Kleurenschaal voor het spectrogram: de eerste die in deze pyqtgraph-versie bestaat.
        for name in ("magma", "inferno", "viridis"):
            try:
                cm = pg.colormap.get(name)
                break
            except Exception:
                continue
        if cm is not None:
            self.spec_img.setLookupTable(cm.getLookupTable(0.0, 1.0, 256))
        lay.addWidget(self.spec_plot, 3)
        self.db_plot = pg.PlotWidget()
        self.db_plot.setMouseEnabled(False, False)
        self.db_plot.hideButtons()
        self.db_plot.setLabel("left", "volume (dBFS)")
        self.db_plot.setXRange(-5, 0, padding=0)
        self.db_plot.setYRange(-90, 0, padding=0)
        self.db_plot.showGrid(y=True, alpha=0.2)
        self.db_curve = self.db_plot.plot(pen=pg.mkPen(25, 150, 70, width=1.5))
        lay.addWidget(self.db_plot, 1)
        self.f0_plot = pg.PlotWidget()
        self.f0_plot.setMouseEnabled(False, False)
        self.f0_plot.hideButtons()
        self.f0_plot.setLabel("left", "f0 (Hz)")
        self.f0_plot.setXRange(-5, 0, padding=0)
        self.f0_plot.setYRange(F0_MIN, 400.0, padding=0)
        self.f0_plot.showGrid(y=True, alpha=0.2)
        self.f0_curve = self.f0_plot.plot(pen=None, symbol="o", symbolSize=4,
                                          symbolBrush=pg.mkBrush(0, 130, 170), symbolPen=pg.mkPen(None))
        lay.addWidget(self.f0_plot, 1)
        self.stem_info = QtWidgets.QLabel()
        lay.addWidget(self.stem_info)
        self.tabs.addTab(w, "Stem")

    # ---- tab: resultaten ----------------------------------------------------------------------------
    def _build_results(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        self.res_info = QtWidgets.QLabel()
        self.res_info.setWordWrap(True)
        lay.addWidget(self.res_info)
        self.tbl = QtWidgets.QTableWidget(0, 5)
        self.tbl.setHorizontalHeaderLabels(["Meting", "Controle (ref.)", "Irrelevant", "Laatste vraag", "Afwijking (z)"])
        self.tbl.horizontalHeader().setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeMode.Stretch)
        self.tbl.verticalHeader().setVisible(False)
        self.tbl.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        lay.addWidget(self.tbl, 3)
        self.qtbl = QtWidgets.QTableWidget(0, 5)
        self.qtbl.setHorizontalHeaderLabels(["#", "Soort", "Notitie", "Antwoord (s)", "Afwijking"])
        self.qtbl.horizontalHeader().setSectionResizeMode(2, QtWidgets.QHeaderView.ResizeMode.Stretch)
        self.qtbl.verticalHeader().setVisible(False)
        self.qtbl.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        lay.addWidget(self.qtbl, 2)
        self.tabs.addTab(w, "Resultaten")
        self.cmp = QtWidgets.QTableWidget(0, 0)
        self.cmp.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tabs.addTab(self.cmp, "Vergelijken")
        self._build_extern()

    # ---- tab: extern (ingevoerde metingen bekijken en corrigeren) ---------------------------------
    def _build_extern(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        info = QtWidgets.QLabel("Hier staan alle handmatig ingevoerde metingen. Dubbelklik op een rij (of kies een rij en "
                                "klik 'Waarde wijzigen') om een verkeerd getal te verbeteren; 'Verwijderen / herstellen' "
                                "haalt een rij uit de grafiek. De oorspronkelijke waarde blijft in extern.csv bewaard.")
        info.setWordWrap(True)
        lay.addWidget(info)
        self.ext_tbl = QtWidgets.QTableWidget(0, 6)
        self.ext_tbl.setHorizontalHeaderLabels(["#", "Tijd", "Soort", "Waarde", "Camera-hartslag", "Status"])
        self.ext_tbl.horizontalHeader().setSectionResizeMode(5, QtWidgets.QHeaderView.ResizeMode.Stretch)
        self.ext_tbl.verticalHeader().setVisible(False)
        self.ext_tbl.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.ext_tbl.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.ext_tbl.cellDoubleClicked.connect(lambda r, c: self.edit_extern(r))
        lay.addWidget(self.ext_tbl, 1)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self._btn("Waarde wijzigen", None, lambda: self.edit_extern(self.ext_tbl.currentRow())))
        row.addWidget(self._btn("Verwijderen / herstellen", None, self.toggle_extern))
        lay.addLayout(row)
        self._ext_ver, self._ext_ids = -1, []
        self.tabs.addTab(w, "Extern")
        # Extra tabblad: klassieke polygraaf met alleen hartslag, huidgeleiding en bloeddruk. Zelfde data en zelfde
        # bediening (hover, scrollen, zoomen) als "Grafieken"; alles wordt sowieso al opgeslagen.
        self.poly_kl = PolyChart(LiveData(self.session), set(METING), fixed_keys=KLASSIEK_KEYS)
        self.tabs.addTab(self.poly_kl, "Klassiek")

    def _update_extern(self, force=False):
        s = self.session
        if not force and s.ext_version == self._ext_ver:
            return
        self._ext_ver = s.ext_version
        entries = s.ext_entries()
        self._ext_ids = [e.id for e in entries]
        self.ext_tbl.setRowCount(len(entries))
        for r, e in enumerate(entries):
            cells = [str(e.id), fmt_stamp(e.t), EXT_KANALEN[e.kanaal][0], e.text(),
                     "" if e.cam_hr is None else "%.0f" % e.cam_hr, e.status()]
            for c, text in enumerate(cells):
                item = QtWidgets.QTableWidgetItem(text)
                if e.deleted:
                    item.setForeground(QtGui.QBrush(QtGui.QColor(150, 150, 150)))
                self.ext_tbl.setItem(r, c, item)

    def edit_extern(self, row):
        if not (0 <= row < len(self._ext_ids)):
            self.session.msg = "Kies eerst een rij op het tabblad Extern."
            return
        e = next(x for x in self.session.ext_entries() if x.id == self._ext_ids[row])
        text, ok = QtWidgets.QInputDialog.getText(self, "Waarde wijzigen", "%s (invoer %d), nu %s. Nieuwe waarde:" % (
            EXT_KANALEN[e.kanaal][0], e.id, e.text()), QtWidgets.QLineEdit.EchoMode.Normal, raw_ext(e.kanaal, e.v1, e.v2))
        if ok and text.strip():
            good, msg = self.session.ext_edit(e.id, text)
            self.session.msg = msg
        self._update_extern(force=True)

    def toggle_extern(self):
        row = self.ext_tbl.currentRow()
        if 0 <= row < len(self._ext_ids):
            self.session.ext_toggle_delete(self._ext_ids[row])
        self._update_extern(force=True)

    def _build_shortcuts(self):
        def sc(key, fn):
            s = QtGui.QShortcut(QtGui.QKeySequence(key), self)
            s.activated.connect(fn)
        # Ondanks dat Spatie ook een knop kan 'indrukken': alle knoppen hebben geen focus (NoFocus), zodat Spatie
        # altijd de beurt wisselt en nooit per ongeluk een eerder geklikte knop activeert.
        sc("R", lambda: self.ask("R"))
        sc("I", lambda: self.ask("I"))
        sc("C", lambda: self.ask("C"))
        sc("0", self.pause)
        sc("Esc", self.pause)
        sc("Space", self.toggle_turn)
        sc("K", self.recalibrate)
        sc("X", lambda: self.session.discard_last())
        sc("L", lambda: self.sfx("lie"))
        sc("T", lambda: self.sfx("true"))
        sc("M", lambda: self.cb_mesh.setChecked(not self.cb_mesh.isChecked()))
        sc("S", lambda: self.cb_flip.setChecked(not self.cb_flip.isChecked()))
        sc("G", lambda: self.cb_meter.setChecked(not self.cb_meter.isChecked()))
        # Ctrl+1..4 (Cmd+1..4 op de Mac) = cursor in het externe veld 1..4.
        for n, (key, _, _) in enumerate(EXT_VELDEN):
            sc("Ctrl+%d" % (n + 1), lambda k=key: self.focus_extern(k))

    # ======================================================================
    # 19. ACTIES (knoppen en toetsen)
    # ----------------------------------------------------------------------
    # WAT:    Vraag kiezen, beurt wisselen, kalibreren, opnemen, instellingen.
    # HOE:    Alle logica zit in de Session; hier worden alleen knoppen doorgegeven.
    #         Opnames krijgen een oplopend nummer (video_1.mp4, video_2.mp4, ...) zodat
    #         aan/uit/aan nooit een eerdere opname overschrijft.
    # ======================================================================

    def ask(self, kind):
        self.session.start_question(kind, self.note.text().strip())
        self.note.clear()

    def pause(self):
        self.session.pause()

    def toggle_turn(self):
        self.session.toggle_turn()

    def recalibrate(self):
        self.video.recalibrate()

    def set_flip(self, on):
        """Beeld omdraaien aan/uit (ook tijdens een sessie); wordt als marker vastgelegd."""
        self.video.flip = bool(on)
        self.session.mark("beeld_omgedraaid", int(bool(on)))

    def focus_extern(self, key):
        """Sneltoets: zet de cursor in een extern veld en selecteer de inhoud, zodat je direct kunt typen."""
        e = self.ext_edits[key]
        e.setFocus()
        e.selectAll()

    def log_extern(self):
        """Alle gevulde velden opslaan. Geslaagde velden worden leeg; bij een typfout blijft het veld staan."""
        msgs = []
        for key, e in self.ext_edits.items():
            text = e.text().strip()
            if not text:
                continue
            ok, msg = self.session.ext_add(key, text)
            msgs.append(msg)
            if ok:
                e.clear()
        if msgs:
            self.session.msg = "  ".join(msgs)
        self.focusWidget() and self.focusWidget().clearFocus()
        self._update_extern(force=True)

    def undo_extern(self):
        self.session.ext_undo_last()
        self._update_extern(force=True)

    def sfx(self, kind):
        err = play_sfx(kind)
        self.session.mark("geluid", kind)
        if err:
            self.session.msg = err

    def toggle_rec(self, what, on):
        if what == "video":
            if on:
                self.rec_n["video"] += 1
                self.video.set_recording(os.path.join(self.session.folder, "video_%d.mp4" % self.rec_n["video"]))
            else:
                self.video.set_recording(None)
        elif self.mic is not None:
            if on:
                self.rec_n["audio"] += 1
                name = "audio_%d.wav" % self.rec_n["audio"]
                self.mic.set_recording(os.path.join(self.session.folder, name))
                self.session.mark("audio_opname_start", name, "%.3f" % now())
            else:
                self.mic.set_recording(None)

    def open_settings(self):
        dlg = SettingsDialog(self, self.session.enabled)
        if dlg.exec():
            self.session.enabled = dlg.result_set()
            self.apply_enabled()

    def apply_enabled(self):
        self.poly.set_enabled(self.session.enabled)

    def closeEvent(self, ev):
        self.timer.stop()
        self.video.stop()
        if self.mic is not None:
            self.mic.stop()
        self.session.close()
        ev.accept()

    # ======================================================================
    # 20. VERVERSEN (10x per seconde)
    # ----------------------------------------------------------------------
    # WAT:    Haalt de nieuwste data bij de workers/Session en tekent het opnieuw.
    # WAAROM: Alleen het zichtbare tabblad wordt bijgewerkt, om de M1 te sparen.
    # ======================================================================

    def _tick(self):
        t = now()
        self._update_video()
        self._update_status(t)
        i = self.tabs.currentIndex()
        if i == 0:
            self._update_timeline(t)
        elif i == 1:
            self._update_graphs(t)
        elif i == 2:
            self._update_stem(t)
        elif i == 4 and self.tick_n % 5 == 0:
            self._update_compare()
        elif i == 5 and self.tick_n % 5 == 0:
            self._update_extern()
        elif i == 6:
            self.poly_kl.tick()
        if self.tick_n % 5 == 0:
            self._update_results()
        self.tick_n += 1

    @staticmethod
    def _to_pix(arr):
        h, w = arr.shape[:2]
        # numpy-beeld (RGB) -> Qt-afbeelding. Het array moet aaneengesloten in het geheugen liggen (zie ascontiguousarray).
        img = QtGui.QImage(arr.data, w, h, 3 * w, QtGui.QImage.Format.Format_RGB888)
        return QtGui.QPixmap.fromImage(img)

    def _update_video(self):
        rgb, eyes = self.video.vis
        # Alleen opnieuw tekenen als er een nieuw frame is (zelfde object = niets veranderd).
        if rgb is not None and rgb is not self.last_vis:
            self.last_vis = rgb
            pix = self._to_pix(np.ascontiguousarray(rgb))
            self.video_label.setPixmap(pix.scaled(self.video_label.size(), QtCore.Qt.AspectRatioMode.KeepAspectRatio,
                                                  QtCore.Qt.TransformationMode.FastTransformation))
        if eyes is not None:
            self.eyes_label.setPixmap(self._to_pix(np.ascontiguousarray(eyes)))
        elif rgb is not None:
            self.eyes_label.setText("geen gezicht")

    def _update_status(self, t):
        s, an, lines = self.session, self.video.analyzer, []
        if an.calibrating:
            lines.append("KALIBREREN %d%%: kijk neutraal in de camera, knipper normaal, praat niet."
                         % int(an.calib_progress(t) * 100))
        else:
            lines.append("Kalibratie klaar. Meten.")
        # Statusregel hartslag: de nieuwste schatting + kwaliteit. Zonder voldoende kwaliteit blijft het 'meten...'.
        hr, hq = s.series["hr"].last(), s.series["hr_q"].last()
        lines.append("Hartslag: %s  (kwaliteit %s)" % (("%.0f /min" % hr) if hr is not None else "meten... (stil zitten, goed licht)",
                                                          "--" if hq is None else "%.2f" % hq))
        if s.q is None:
            lines.append("Geen vraag actief (pauze).")
        else:
            beurt = "TESTPERSOON praat" if s.turn == "testpersoon" else "afnemer praat"
            extra = ""
            if s.turn == "testpersoon" and s.q.t_turn is not None and not s.q.finalized:
                extra = "  (%.0f s)" % (t - s.q.t_turn)
            lines.append("Vraag %d: %s  |  %s%s" % (s.q.id, KIND_NAME[s.kind], beurt, extra))
        lines.append("Video %.0f fps %dx%d%s  |  %s" % (self.video.fps, self.video.size[0], self.video.size[1], "" if an.face else " (GEEN GEZICHT)",
                     ("Microfoon: %s%s" % (self.mic.name, " | spraak" if self.mic.latest.get("speech") else ""))
                     if self.mic else "Geen audio"))
        if self.video.error:
            lines.append("Let op: " + self.video.error)
        if self.video.eof:
            lines.append("Videobestand is afgelopen.")
        if self.mic is not None and self.mic.status:
            lines.append("Audio-waarschuwing: " + self.mic.status)
        if s.msg:
            lines.append(s.msg)
        self.status.setText("\n".join(lines))
        self.btn_turn.setText("Antwoord afronden (Spatie)" if s.turn == "testpersoon"
                              else "Testpersoon praat (Spatie)")

    def _update_timeline(self, t):
        with self.session.mlock:
            marks = list(self.session.marks)
        self.tl.set_marks(marks, self.session.ext_snapshot())

    def _update_graphs(self, t):
        self.poly.tick()

    def _update_stem(self, t):
        if self.mic is None:
            self.stem_info.setText("Geen audio actief.")
            return
        spec = self.mic.an.get_spec()
        lo = float(np.percentile(spec, 20))              # automatisch contrast: ook zachte geluiden zichtbaar
        hi = max(float(np.percentile(spec, 99.8)), lo + 35.0)
        self.spec_img.setImage(spec, autoLevels=False, levels=(lo, hi))
        if not self.spec_rect_set:                       # pas NA het eerste beeld (x: -5..0 s, y: 0..SPEC_FMAX in kHz)
            fk = self.mic.an.fmax_khz
            self.spec_img.setRect(QtCore.QRectF(-5.0, 0.0, 5.0, fk))
            self.spec_plot.setYRange(0, fk, padding=0)
            self.spec_rect_set = True
        x, y = self.session.series["f0"].get(t - 5.0)
        self.f0_curve.setData(x - t, y)
        ok = np.isfinite(y)
        if ok.any():                                    # y-as past zich aan (ook voor hoge tonen)
            lo, hi = float(y[ok].min()), float(y[ok].max())
            pad = max(0.15 * (hi - lo), 15.0)
            self.f0_plot.setYRange(max(lo - pad, 0.0), hi + pad, padding=0)
        xd, yd = self.session.series["db_raw"].get(t - 5.0)
        self.db_curve.setData(xd - t, yd)
        lt = self.mic.latest
        live = "nu: %.0f dBFS, f0 %s Hz" % (lt.get("db_raw") or -99, "--" if lt.get("f0") is None else "%.0f" % lt["f0"])
        self.stem_info.setText(live + "  |  Ruisvloer %.0f dBFS  |  Praat (jitter/shimmer): %s  |  spraak: %s"
                               % (self.mic.an.floor, "aan" if self.mic.an.use_praat else "NIET geinstalleerd (jitter/shimmer = --)",
                                  "ja" if self.mic.latest.get("speech") else "nee"))

    @staticmethod
    def _top_text(dev, last):
        zs = dev["z"].get(last.id, {}) if (last is not None and dev["ready"]) else {}
        if not zs:
            return ""
        top = sorted(zs.items(), key=lambda kv: -abs(kv[1]))[:3]
        return "<br>Grootste afwijkingen laatste vraag: " + ", ".join(
            "%s %+.1f %s" % (METING[k]["label"].split(" (")[0], z, "\u2191" if z > 0 else "\u2193") for k, z in top)

    def _update_compare(self):
        """Matrix: alle metingen x alle vragen, gekleurd op afwijking (z). Zo zie je in één oogopslag
        welke vraag op welke meting afwijkt van de controlevragen."""
        recs, dev = self.session.live_results()
        good = [r for r in recs if r.ok]
        keys = list(dev["ref"])
        if not dev["ready"] or not good or not keys:
            self.cmp.setRowCount(0)
            self.cmp.setColumnCount(1)
            self.cmp.setHorizontalHeaderLabels(["Nog te weinig vragen: nodig >= %d controle en >= %d irrelevant"
                                                % (dev["need_ctrl"], dev["need_irr"])])
            return
        self.cmp.setColumnCount(len(good) + 1)
        self.cmp.setRowCount(len(keys) + 1)
        self.cmp.setHorizontalHeaderLabels(["Controle (ref.)"] + ["#%d %s" % (r.id, r.kind) for r in good])
        self.cmp.setVerticalHeaderLabels([METING[k]["label"] for k in keys] + ["TOTAALSCORE"])
        for r, k in enumerate(keys):
            self.cmp.setItem(r, 0, QtWidgets.QTableWidgetItem(fmt(dev["ref"][k])))
            for c, q in enumerate(good, start=1):
                z = dev["z"].get(q.id, {}).get(k)
                item = QtWidgets.QTableWidgetItem("--" if z is None else "%+.1f" % z)
                if z is not None:
                    item.setBackground(QtGui.QBrush(dev_color(z)))
                    item.setForeground(QtGui.QBrush(QtGui.QColor(0, 0, 0)))
                self.cmp.setItem(r, c, item)
        for c, q in enumerate(good, start=1):
            sc = dev["score"].get(q.id)
            item = QtWidgets.QTableWidgetItem("--" if sc is None else "%.2f" % sc)
            if sc is not None:
                item.setBackground(QtGui.QBrush(dev_color(sc)))
                item.setForeground(QtGui.QBrush(QtGui.QColor(0, 0, 0)))
            self.cmp.setItem(len(keys), c, item)

    def _update_results(self):
        recs, dev = self.session.live_results()
        last = recs[-1] if recs else None
        score = dev["score"].get(last.id) if (last is not None and dev["ready"]) else None
        if dev["ready"]:
            txt = "" if score is not None else "te weinig metingen voor een totaalscore"
        else:
            txt = "wacht op vragen: controle %d/%d, irrelevant %d/%d (antwoord >= %.0f s)" % (
                dev["n_ctrl"], dev["need_ctrl"], dev["n_irr"], dev["need_irr"], MIN_ANSWER_S)
        self.meter.set_score(score, txt)
        self.res_info.setText(
            "<b>Afwijking t.o.v. de controlevragen.</b> "
            "Groen = zoals bij controle, rood = sterk afwijkend (richting: pijltje). "
            "Controle: %d, irrelevant: %d afgeronde vragen." % (dev["n_ctrl"], dev["n_irr"])
            + self._top_text(dev, last))
        rows = [m for m in METINGEN if m[0] in self.session.enabled and m[4] != "none"]
        self.tbl.setRowCount(len(rows))
        zs = dev["z"].get(last.id, {}) if last is not None else {}
        for r, m in enumerate(rows):
            k = m[0]
            z = zs.get(k)
            cells = [m[1], fmt(dev["ref"].get(k)), fmt(dev["irr"].get(k)),
                     fmt(last.values.get(k)) if last is not None else "--",
                     "--" if z is None else "%+.1f %s" % (z, "↑" if z > 0 else "↓")]
            for c, text in enumerate(cells):
                item = QtWidgets.QTableWidgetItem(text)
                if c == 4:
                    item.setBackground(QtGui.QBrush(dev_color(z)))
                    item.setForeground(QtGui.QBrush(QtGui.QColor(0, 0, 0) if z is not None else QtGui.QColor(110, 110, 110)))
                self.tbl.setItem(r, c, item)
        self.qtbl.setRowCount(len(recs))
        for r, q in enumerate(recs):
            sc = dev["score"].get(q.id) if dev["ready"] else None
            cells = [str(q.id), KIND_NAME[q.kind], q.note, "%.1f" % q.win_s, "--" if sc is None else "%.2f" % sc]
            for c, text in enumerate(cells):
                item = QtWidgets.QTableWidgetItem(text)
                if c == 1:
                    item.setBackground(QtGui.QBrush(QtGui.QColor(*KIND_COL[q.kind])))
                if c == 4 and sc is not None:
                    item.setBackground(QtGui.QBrush(dev_color(sc)))
                    item.setForeground(QtGui.QBrush(QtGui.QColor(0, 0, 0)))
                self.qtbl.setItem(r, c, item)


def _apply_light_theme(app):
    R = QtGui.QPalette.ColorRole
    pal = QtGui.QPalette()
    for role, col in ((R.Window, (240, 240, 240)), (R.WindowText, (30, 30, 30)), (R.Base, (255, 255, 255)),
                      (R.AlternateBase, (245, 245, 245)), (R.Text, (30, 30, 30)), (R.Button, (233, 233, 233)),
                      (R.ButtonText, (30, 30, 30)), (R.Highlight, (0, 120, 215)), (R.HighlightedText, (255, 255, 255)),
                      (R.ToolTipBase, (255, 255, 225)), (R.ToolTipText, (20, 20, 20)),
                      (R.PlaceholderText, (130, 130, 130))):
        pal.setColor(role, QtGui.QColor(*col))
    app.setPalette(pal)
    pg.setConfigOptions(imageAxisOrder="row-major", background=(255, 255, 255), foreground=(60, 60, 60),
                        antialias=False)


def run_gui(session, video, mic, settings_path):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    app.setStyle("Fusion")
    _apply_light_theme(app)
    win = MainWindow(session, video, mic, settings_path)
    win.show()
    return app, win


# ======================================================================
# 22. TERUGKIJKEN (--bekijk)
# ----------------------------------------------------------------------
# WAT:    Opent een opgeslagen sessie in dezelfde polygraaf-grafiek als live: scrollen, in- en
#         uitzoomen (10 s tot hele sessie), vragen aanklikken om erheen te springen.
# HOE:    python leugendetector3000.py --bekijk logs/sessie_XXX
# ======================================================================

class ReviewWindow(QtWidgets.QMainWindow):
    def __init__(self, folder):
        super().__init__()
        self.folder = folder
        self.data = FileData(folder)
        self.setWindowTitle("Leugendetector 3000 - terugkijken: " + os.path.basename(os.path.normpath(folder)))
        self.resize(1400, 850)
        self.chart = PolyChart(self.data, standaard_aan(), width_s=30.0)
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        hl = QtWidgets.QHBoxLayout(central)
        side = QtWidgets.QVBoxLayout()
        self.tbl = QtWidgets.QTableWidget(0, 3)
        self.tbl.setHorizontalHeaderLabels(["#", "Soort", "Notitie"])
        self.tbl.horizontalHeader().setSectionResizeMode(2, QtWidgets.QHeaderView.ResizeMode.Stretch)
        self.tbl.verticalHeader().setVisible(False)
        self.tbl.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tbl.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.tbl.cellClicked.connect(self.jump)
        self.tl = TimelineList(self.jump_time)
        self.tl.set_marks(self.data.markers, self.data.extern)
        self.side_tabs = QtWidgets.QTabWidget()
        self.side_tabs.addTab(self.tl, "Tijdlijn")
        self.side_tabs.addTab(self.tbl, "Vragen")
        self.side_tabs.setFixedWidth(470)
        side.addWidget(self.side_tabs, 1)
        b = QtWidgets.QPushButton("Metingen kiezen...")
        b.clicked.connect(self.choose)
        side.addWidget(b)
        hl.addLayout(side)
        right = QtWidgets.QVBoxLayout()
        right.addWidget(self.chart, 1)
        self.scroll = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.scroll.setRange(0, 1000)
        self.scroll.valueChanged.connect(self.slider_moved)
        right.addWidget(self.scroll)
        hl.addLayout(right, 1)
        self._sync = False
        self.chart.range_cb = self.range_changed
        self.q_rows = sorted(self.data.q_spans)
        self.tbl.setRowCount(len(self.q_rows))
        for r, (a, b_, kind, qid) in enumerate(self.q_rows):
            note = self.data.notes.get(qid, (0, "", ""))[2]
            for c, text in enumerate([str(qid), KIND_NAME[kind], note]):
                item = QtWidgets.QTableWidgetItem(text)
                if c == 1:
                    item.setBackground(QtGui.QBrush(QtGui.QColor(*KIND_COL[kind])))
                    item.setForeground(QtGui.QBrush(QtGui.QColor(255, 255, 255)))
                self.tbl.setItem(r, c, item)
        self.chart.set_x(self.data.t_start(), self.data.t_start() + 30.0)

    def jump(self, row, col):
        a, b, kind, qid = self.q_rows[row]
        w = max(b - a + 4.0, 10.0)
        self.chart.set_x(a - 2.0, a - 2.0 + w, user=True, animate=True)

    def jump_time(self, t):
        w = self.chart.width_s
        self.chart.set_x(t - w / 2.0, t + w / 2.0, user=True, animate=True)

    def choose(self):
        dlg = SettingsDialog(self, self.chart.enabled)
        if dlg.exec():
            self.chart.set_enabled(dlg.result_set())
            self.chart.refresh()

    def range_changed(self, x0, x1):
        total = max(self.data.t_end() - self.data.t_start(), 1e-6)
        span = max(total - (x1 - x0), 1e-6)
        self._sync = True
        self.scroll.setValue(int(np.clip((x0 - self.data.t_start()) / span, 0, 1) * 1000))
        self._sync = False

    def slider_moved(self, v):
        if self._sync:
            return
        total = self.data.t_end() - self.data.t_start()
        w = self.chart.width_s
        x0 = self.data.t_start() + max(total - w, 0.0) * v / 1000.0
        self.chart.set_x(x0, x0 + w, user=True)


def run_review(folder):
    if not os.path.exists(os.path.join(folder, "video.csv")) and not os.path.exists(os.path.join(folder, "audio.csv")):
        sys.exit("Geen video.csv/audio.csv in " + folder)
    if _QT_ERROR is not None:
        sys.exit("PyQt6/pyqtgraph ontbreekt (%s).\nInstalleer:  pip install PyQt6 pyqtgraph" % _QT_ERROR)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    app.setStyle("Fusion")
    _apply_light_theme(app)
    win = ReviewWindow(folder)
    win.show()
    sys.exit(app.exec())



# ======================================================================
# 23. VIDEO + AUDIO SAMENVOEGEN (--samenvoegen)
# ----------------------------------------------------------------------
# WAT:    Maakt van video_N.mp4 en audio_N.wav één mp4 met geluid (samen_video_N.mp4).
# WAAROM: Tijdens de sessie worden beeld en geluid apart opgenomen (zo kan de ene nooit de andere
#         ophouden). Ze zijn wel op dezelfde klok getimed. Twee dingen moeten bij het samenvoegen
#         rechtgezet worden, anders loopt het uit de pas:
#         1. Snelheid: de video wordt met een vaste "30 fps" opgeslagen, maar de camera levert in werkelijkheid
#            bijv. 33 fps. Uit video_N_tijden.csv rekenen we de echte snelheid uit en zetten elk beeld op het goede moment.
#         2. Beginpunt: audio en video beginnen niet precies tegelijk; het verschil (uit markers.csv en
#            de tijdenlijst) wordt gecorrigeerd. Loopt de camera zelf achter (Continuity Camera), start dan
#            het programma met --video-delay 0.2 (of wat bij jou past); dat zit dan al in de tijden.
# HOE:    Gebruikt ffmpeg (brew install ffmpeg, of pip install imageio-ffmpeg).
# ======================================================================

def find_ffmpeg():
    import shutil
    path = shutil.which("ffmpeg")
    if path:
        return path
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def merge_av(folder):
    ff = find_ffmpeg()
    if not ff:
        print("ffmpeg niet gevonden. Installeer het met:  brew install ffmpeg   (of:  pip install imageio-ffmpeg)")
        return
    starts = {}                                            # audiobestand -> tijd (zelfde klok) waarop de opname begon
    mpath = os.path.join(folder, "markers.csv")
    if os.path.exists(mpath):
        with open(mpath, newline="") as fh:
            for r in csv.reader(fh):
                if len(r) >= 4 and r[1] == "audio_opname_start":
                    try:
                        starts[r[2]] = float(r[3])
                    except ValueError:
                        pass
    n_ok = 0
    for vf in sorted(f for f in os.listdir(folder) if f.startswith("video_") and f.endswith(".mp4")):
        base = vf[:-4]
        tpath = os.path.join(folder, base + "_tijden.csv")
        if not os.path.exists(tpath):
            print("Geen tijdenlijst voor", vf, "- overgeslagen.")
            continue
        with open(tpath, newline="") as fh:
            ts = [float(r[1]) for r in list(csv.reader(fh))[1:] if len(r) >= 2]
        if len(ts) < 2 or ts[-1] <= ts[0]:
            continue
        t0, t1 = ts[0], ts[-1]
        fps = (len(ts) - 1) / (t1 - t0)                     # echte beeldsnelheid
        best = None
        for aname, ta in starts.items():                    # de audio die het meest overlapt met deze video
            apath = os.path.join(folder, aname)
            if not os.path.exists(apath):
                continue
            with wave.open(apath) as w:
                dur = w.getnframes() / float(w.getframerate())
            overlap = min(t1, ta + dur) - max(t0, ta)
            if overlap > 0 and (best is None or overlap > best[0]):
                best = (overlap, aname, ta)
        if best is None:
            print("Geen audio gevonden die bij", vf, "hoort (zette je 'Audio opnemen' aan?).")
            continue
        _, aname, ta = best
        off = ta - t0                                       # > 0: audio begint later dan de video
        vfilter = "setpts=N/(%.5f*TB)" % fps + ("" if off >= 0 else "+%.4f/TB" % (-off))
        out = os.path.join(folder, "samen_" + base + ".mp4")
        cmd = [ff, "-y", "-loglevel", "error", "-i", os.path.join(folder, vf), "-i", os.path.join(folder, aname),
               "-filter:v", vfilter, "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
               "-c:a", "aac"]
        if off > 0.001:
            cmd += ["-af", "adelay=%d:all=1" % round(off * 1000)]
        cmd += ["-map", "0:v:0", "-map", "1:a:0", "-shortest", out]
        print("%s + %s -> %s   (echte snelheid %.2f fps, audio %+0.3f s t.o.v. video)" % (vf, aname, os.path.basename(out), fps, off))
        try:
            subprocess.run(cmd, check=True)
            n_ok += 1
        except Exception as e:
            print("ffmpeg gaf een fout:", e)
    print("Klaar: %d bestand(en) gemaakt." % n_ok if n_ok else "Er is niets samengevoegd.")


# ======================================================================
# 21. HOOFDPROGRAMMA
# ----------------------------------------------------------------------
# WAT:    Leest de opdrachtregel, maakt sessiemap + Session, start camera en microfoon
#         (in de hoofdthread, vanwege macOS-toestemmingen) en opent het dashboard.
# HOE:    Afsluiten = venster sluiten; dan worden alle bestanden netjes dichtgedaan.
# ======================================================================

def main():
    ap = argparse.ArgumentParser(description="Leugendetector 3000 (afwijkingsmeter t.o.v. controlevragen)")
    ap.add_argument("--input", "-i", default="0", help="cameranummer (0) of pad naar videobestand")
    ap.add_argument("--camera-lijst", action="store_true", help="toon beschikbare camera's")
    ap.add_argument("--audio-lijst", action="store_true", help="toon beschikbare microfoons")
    ap.add_argument("--audio-device", type=int, default=None, help="microfoonnummer (zie --audio-lijst)")
    ap.add_argument("--geen-audio", action="store_true", help="geen microfoon gebruiken")
    ap.add_argument("--res", default=CAMERA_RES, help="cameraresolutie, bijv. 1280x720 (standaard: CAMERA_RES bovenin het script)")
    ap.add_argument("--rotate", type=int, default=0, choices=[0, 90, 180, 270], help="beeld draaien")
    ap.add_argument("--flip", "--spiegel", dest="flip", action="store_true", help="camerabeeld horizontaal omdraaien (spiegelen)")
    ap.add_argument("--geen-flip", dest="geen_flip", action="store_true", help="beeld NIET omdraaien (ook als BEELD_OMDRAAIEN = True)")
    ap.add_argument("--video-delay", type=float, default=0.0, help="seconden dat de camera achterloopt")
    ap.add_argument("--calib-seconds", type=float, default=CALIB_SECONDS)
    ap.add_argument("--opslaan-video", action="store_true", help="video meteen opnemen (mp4)")
    ap.add_argument("--opslaan-audio", action="store_true", help="audio meteen opnemen (wav)")
    ap.add_argument("--naam", default="sessie", help="naam van de opname, bijv. testJan: de map heet dan logs/testJan_<datum>_<tijd>")
    ap.add_argument("--map", default="logs", help="map voor sessies (standaard logs)")
    ap.add_argument("--analyse", metavar="SESSIEMAP", nargs="+", help="analyseer een of meer eerdere sessies")
    ap.add_argument("--extern-importeren", dest="extern_import", metavar=("SESSIEMAP", "BESTAND.csv"), nargs=2,
                    help="externe metingen (hartslag, spo2, bloeddruk, ohm) achteraf uit een CSV aan een sessie toevoegen")
    ap.add_argument("--samenvoegen", metavar="SESSIEMAP", help="video_N.mp4 en audio_N.wav samenvoegen tot samen_video_N.mp4 (synchroon, via ffmpeg)")
    ap.add_argument("--bekijk", metavar="SESSIEMAP", help="sessie terugkijken in de polygraaf-grafiek (scrollen/zoomen)")
    ap.add_argument("--zonder", default="", help="komma-lijst indicatoren om weg te laten (met --analyse)")
    ap.add_argument("--alleen", default="", help="komma-lijst indicatoren om als enige te gebruiken")
    args = ap.parse_args()

    if args.camera_lijst:
        return list_cameras()
    if args.audio_lijst:
        print(sd.query_devices() if sd else "sounddevice niet geinstalleerd (pip install sounddevice)")
        return
    if args.extern_import:
        return importeer_extern(*args.extern_import)
    if args.samenvoegen:
        return merge_av(args.samenvoegen)
    if args.bekijk:
        return run_review(args.bekijk)
    if args.analyse:
        return run_analysis(args.analyse, args.zonder, args.alleen)
    if _QT_ERROR is not None:
        sys.exit("PyQt6/pyqtgraph ontbreekt (%s).\nInstalleer:  pip install PyQt6 pyqtgraph" % _QT_ERROR)

    naam = re.sub(r"[^A-Za-z0-9_-]+", "_", args.naam.strip()).strip("_") or "sessie"      # veilig als mapnaam
    folder = os.path.join(args.map, "%s_%s" % (naam, datetime.now().strftime("%Y%m%d_%H%M%S")))
    session = Session(folder, meta=dict(argv=sys.argv[1:], naam=naam, start=datetime.now().isoformat(timespec="seconds"), start_t=round(now(), 3),
                                        opencv=cv2.__version__, numpy=np.__version__,
                                        parselmouth=bool(parselmouth)))
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)   # eerst: Qt-app
    try:
        video = VideoWorker(session, args.input, args.res, args.rotate, (False if args.geen_flip else (args.flip or BEELD_OMDRAAIEN)),
                            args.video_delay, args.calib_seconds)
    except Exception as e:
        sys.exit(str(e))
    mic = None
    if not args.geen_audio:
        if sd is None:
            print("Waarschuwing: sounddevice ontbreekt, geen audio. (pip install sounddevice)")
        else:
            try:
                mic = MicWorker(session, args.audio_device, use_praat=True)
                if parselmouth is None:
                    print("Info: Parselmouth ontbreekt: jitter/shimmer blijven '--'. (pip install praat-parselmouth)")
            except Exception as e:
                print("Waarschuwing: microfoon niet te openen:", e)
    session.save_meta(audio_device=getattr(mic, "name", None), samplerate=getattr(mic, "fs", None),
                      beeld_omgedraaid=bool(video.flip))
    print("Sessiemap:", folder)

    video.start()
    if mic:
        mic.start()
    settings_path = None                                   # (instellingen worden niet meer onthouden: zie AAN_BIJ_START)
    session.enabled = standaard_aan()
    app, win = run_gui(session, video, mic, settings_path)
    if args.opslaan_video:
        win.cb_video.setChecked(True)
    if args.opslaan_audio and mic:
        win.cb_audio.setChecked(True)
    code = app.exec()
    session.save_meta(kalibratie=video.analyzer.base)
    write_timeline_file(os.path.join(folder, "tijdlijn.txt"), session.marks, session.ext_snapshot())
    try:                                                   # samenvatting.txt: dezelfde tabel als --analyse
        import contextlib
        with open(os.path.join(folder, "samenvatting.txt"), "w") as fh, contextlib.redirect_stdout(fh):
            run_analysis(folder)
    except Exception:
        pass
    sys.exit(code)


if __name__ == "__main__":
    main()
