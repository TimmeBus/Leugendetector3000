# Handleiding Leugendetector 3000 (MacBook M1, VS Code) BELANGRIJK: GESCHREVEN DOOR CLAUDE!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

Versie: eindversie. Het programma is met testcode gecontroleerd, maar nog niet met echte camera en microfoon. Hoofdstuk 10 zegt wat je als eerste moet controleren.

## Inhoud
1. Snel starten
2. Eenmalig installeren
3. Camera en microfoon kiezen
4. Een sessie afnemen
5. Sneltoetsen
6. Het scherm: tabbladen
7. Externe metingen invoeren
8. Hoe de vergelijking werkt
9. Instellingen: metingen aan of uit, beeld, resolutie
10. Eerst controleren
11. Opgeslagen bestanden, terugkijken en analyseren

---

## 1. Snel starten

Elke keer dat je start, in een terminal in VS Code (Ctrl+`), in deze volgorde:

```
cd ~/Leugendetector3000
source .venv/bin/activate
python -W ignore leugendetector3000.py --input 1 --audio-device 2 --naam testJan
```

- `--input 1` is de iPhone-camera en `--audio-device 2` is de iPhone-microfoon (bij jou). Controleer de nummers met `--camera-lijst` en `--audio-lijst` als iets niet werkt.
- `--naam testJan` is de naam van de opname. Vervang `testJan` door wat je wilt. De sessiemap heet dan `logs/testJan_<datum>_<tijd>`. Laat je `--naam` weg, dan heet hij `sessie_<datum>_<tijd>`. Spaties en rare tekens worden `_`.
- `-W ignore` onderdrukt de waarschuwingen. Het script doet dat zelf ook al.
- Met opname van beeld en geluid meteen aan:
  ```
  python -W ignore leugendetector3000.py --input 1 --audio-device 2 --naam testJan --opslaan-video --opslaan-audio
  ```
- Alleen de MacBook (camera en microfoon van de Mac):
  ```
  python -W ignore leugendetector3000.py --audio-device 0 --naam testJan
  ```
- Stoppen: het venster sluiten.
- Terugkijken: `python leugendetector3000.py --bekijk logs/testJan_<datum>_<tijd>`

Krijg je `command not found: python` of `No module named 'cv2'`? Dan is de `.venv` niet actief. Je prompt moet met `(.venv)` beginnen. Draai het script ook niet met `/opt/homebrew/bin/python3`, want dat heeft de pakketten niet. In VS Code kun je de `.venv` kiezen via "Python: Select Interpreter".

## 2. Eenmalig installeren

1. Maak een map `Leugendetector3000` en zet daarin `leugendetector3000.py`, `LieSFX.mp3` en `TrueSFX.mp3`.
2. Open de map in VS Code (Bestand > Map openen) en open de terminal met Ctrl+`.
3. Python 3.9 tot en met 3.12 is nodig (jij hebt 3.10). Maak en start de venv:
   ```
   python3 -m venv .venv
   source .venv/bin/activate
   ```
4. Installeer de pakketten:
   ```
   pip install --upgrade pip
   pip install mediapipe==0.10.14 numpy scipy PyQt6 pyqtgraph sounddevice praat-parselmouth
   ```
5. Controleer:
   ```
   python -c "import mediapipe, PyQt6, pyqtgraph, scipy, sounddevice, parselmouth, cv2; print('alles ok')"
   ```
6. Certificaten, eenmalig (anders faalt het downloaden van het schoudermodel met `CERTIFICATE_VERIFY_FAILED`):
   ```
   pip install certifi
   export SSL_CERT_FILE=$(python -c "import certifi; print(certifi.where())")
   ```
   Doe dit in het terminalvenster waarin je het eerst start. Het model wordt daarna lokaal bewaard.
7. Toestemmingen op de Mac: Systeeminstellingen > Privacy en beveiliging > **Camera** en **Microfoon**. Zet VS Code aan en start VS Code daarna opnieuw.
8. Voor het samenvoegen van beeld en geluid (hoofdstuk 11): `brew install ffmpeg` (of `pip install imageio-ffmpeg`).

Bij de fout "Qt platform plugin cocoa": `pip uninstall -y opencv-python opencv-contrib-python` en daarna `pip install opencv-contrib-python-headless`.

## 3. Camera en microfoon kiezen

### Alleen de MacBook
```
python -W ignore leugendetector3000.py --audio-device 0
```

### Met iPhone-camera en iPhone-microfoon (Continuity Camera)
1. Zet de iPhone vergrendeld in een standaard. Wifi en Bluetooth staan aan, en de iPhone en de Mac hebben dezelfde Apple Account.
2. Zoek de nummers:
   ```
   python -W ignore leugendetector3000.py --camera-lijst
   python -W ignore leugendetector3000.py --audio-lijst
   ```
   Bij jou: camera 0 is de MacBook en camera 1 de iPhone. Audio 0 is de MacBook-microfoon en 2 de iPhone-microfoon. Fouten over camera 2 tot en met 5 mag je negeren.
3. Start met `--input 1 --audio-device 2` (iPhone-camera met MacBook-microfoon: `--input 1 --audio-device 0`).
4. Handige opties: `--rotate 90` (of 270) als het beeld op zijn kant staat, `--video-delay 0.2` als het beeld achterloopt op het geluid, `--res 1280x720` voor een lagere resolutie.

Goed om te weten:
- De iPhone heeft een paar seconden nodig om op te starten.
- Kies geen luidsprekers of AirPods als microfoon (slechte stemkwaliteit of geen invoer).
- **Een hotspot werkt niet** met draadloze Continuity Camera. De iPhone mag zijn mobiele data niet delen en de Mac mag zijn internet niet delen. Een Wi-Fi-netwerk zonder internet is wel goed, want de verbinding loopt rechtstreeks tussen de twee apparaten.
- Werkt het draadloos niet, gebruik dan een USB-kabel. De iPhone moet dan "vertrouw deze Mac" hebben. Controleer daarna de nummers opnieuw met `--camera-lijst` en `--audio-lijst`.
- Het programma heeft tijdens de sessie zelf geen internet nodig.

## 4. Een sessie afnemen

1. **Kalibratie** (20 s, start vanzelf): kijk neutraal in de camera, knipper normaal en praat niet. Opnieuw kalibreren kan met `k`.
2. Zorg dat gezicht, schouders en oren in beeld zijn. Filmen met alleen schouders en gezicht is prima.
3. Typ eventueel een notitie (klik in het veld) en druk **r / i / c** (relevant, irrelevant, controle). Stel dan de vraag.
4. **Spatie** zodra de vraag helemaal klaar is en de testpersoon begint. Het antwoordvenster (maximaal 20 s) loopt dan.
5. **Spatie** (of direct een nieuwe r/i/c) als het antwoord klaar is.
6. Typ eventueel de externe metingen (hoofdstuk 7), bij voorkeur bij elke vraag.
7. Je hebt minstens **2 controlevragen en 1 irrelevante vraag** nodig voordat de kleuren verschijnen. Meer controlevragen (5 tot 8) geeft een betrouwbaardere referentie.
8. Geluidseffecten: `l` is LieSFX en `t` is TrueSFX. Gebruik ze niet tijdens een antwoord, want de microfoon hoort ze.
9. `x` negeert de vorige vraag (bijvoorbeeld onderbroken of hoesten). Nogmaals `x` telt hem weer mee. De vraag blijft in de bestanden staan (kolom `genegeerd`).
10. Afsluiten: venster sluiten. Er komen dan automatisch een `samenvatting.txt` en een `tijdlijn.txt` in de sessiemap.

De microfoon hoort ook de afnemer. Alleen het antwoordvenster telt mee, dus wissel de beurt echt met Spatie.

**Reactietijd:** de tijd tussen het indrukken van Spatie en het begin van de eerste nieuwe spraak. Klonk er bij het indrukken nog spraak (de laatste woorden van de vraag), dan telt dat niet. Pas spraak na een stilte telt. Gaat de spraak langer dan 1,5 s ononderbroken door, dan is het antwoord direct begonnen en is de reactietijd ongeveer 0. Hoort de microfoon zowel de vraagsteller als de testpersoon, dan kan het programma die niet scheiden. Druk Spatie dus pas als de vraag klaar is.

## 5. Sneltoetsen

| Toets | Actie |
| --- | --- |
| r / i / c | nieuwe vraag: relevant, irrelevant, controle |
| Spatie | beurt wisselen: testpersoon begint of is klaar |
| 0 of Esc | pauze |
| x | vorige vraag negeren of herstellen |
| k | opnieuw kalibreren |
| m | gezichtsmesh in het beeld aan of uit |
| s | beeld spiegelen aan of uit |
| g | leugenmeter aan of uit |
| l / t | geluidseffect LieSFX / TrueSFX |
| Ctrl+1 tot Ctrl+4 | cursor in extern veld 1 tot 4 (op de Mac Cmd+1 tot Cmd+4) |
| Enter (in een extern veld) | alle gevulde velden opslaan |
| Tab | volgend extern veld |

## 6. Het scherm: tabbladen

- **Tijdlijn:** een logboek met regels als `[mm:ss,xx] Controlevraag 1 start`. Het toont vraag start (met notitie), testpersoon aan de beurt, spraak begint (reactietijd), spraak eindigt, antwoord klaar, pauze, vraag genegeerd of hersteld, geluidseffecten, externe metingen, kalibratie en opnames. De nummering telt per vraagsoort. Een vinkje bovenaan toont ook elke knipper, blikverandering en verzitting. De tijd is in seconden sinds het starten van het programma, dezelfde als de tijd-as van de grafiek.
- **Grafieken:** alle metingen onder elkaar in één grafiek met één tijd-as (polygraafstijl).
  - Links staat de afkorting, rechts de waarde (op de plek van je muis, anders de nieuwste). Een muis op een lijn toont volledige naam, waarde en tijd.
  - Elke lijn schaalt zichzelf, dus ook heel hoge of lage waarden blijven in beeld.
  - De achtergrond krijgt een lichte kleur zolang een vraag loopt: oranje relevant, blauw irrelevant, paars controle. Het antwoordvenster is iets sterker gekleurd.
  - Zoomen: muiswiel of twee vingers omhoog of omlaag (of de knoppen 10 s, 30 s, 1/3/10 min). Het zoomen glijdt zacht. Scrollen: slepen, twee vingers opzij of Shift + wiel. Live volgt de grafiek "nu" tot je wegscrolt. De knop **Live volgen** brengt je terug. Je kunt ongeveer 15 minuten terugscrollen.
  - Een half doorzichtige lijn betekent dat de meting onzeker is (bijvoorbeeld de pupil).
  - Afkortingen: OOG oogopening, PUP pupil, KNIP knipperen, BL-H/BL-V blik, BL-W blikverandering, WEN wenkbrauwen, FRO fronsen, LIP lipcompressie, GLI glimlach, ROOD gezichtsrood, HFD hoofd t.o.v. camera, F0 toonhoogte, VOL volume, ALF stemspanning (alpha-ratio), HNR stemhelderheid, SPR spreeksnelheid, H-LR/H-OO/H-SC hoofd links-rechts, op-neer en schuin, SCH schouders, VER verzitten, H-GZ hand voor gezicht, HRT hartslag (camera), HR-X hartslag extern, SPO2, BD-B/BD-O bloeddruk boven en onder, GSR huidgeleiding.
- **Stem:** spectrogram en toonhoogtelijn van de laatste seconden.
- **Resultaten:** de meter (standaard verborgen, zie hieronder) en de 3 grootste afwijkingen van de laatste vraag.
- **Vergelijken:** alle metingen (rijen) tegen alle vragen (kolommen), gekleurd op afwijking van de controlevragen, met onderaan de TOTAALSCORE.
- **Extern:** lijst van alle ingevoerde externe metingen, met wijzigen, verwijderen en herstellen (hoofdstuk 7).
- **Klassiek:** een klassieke polygraaf met alleen drie banen: hartslag (camera), huidgeleiding (GSR) en bloeddruk boven. Dezelfde bediening als bij Grafieken. Huidgeleiding en bloeddruk zijn losse stippen, omdat je ze zelf typt.

**Leugenmeter:** de groen-rode balk onder het beeld staat standaard verborgen. Aanzetten kan met het vinkje **Leugenmeter (G)** of de toets G. Wil je hem standaard zien, zet dan `TOON_LEUGENMETER = True` bovenin het script.

De knoppen **Alleen stem** en **Alleen video** in Instellingen zetten in één klik de andere metingen uit.

## 7. Externe metingen invoeren

Onder de knoppen staan vier velden naast elkaar, in vaste volgorde: **1 Hartslag**, **2 SpO2**, **3 Bloeddruk** (124/81) en **4 Huidweerstand** (MOhm, max 20).

- Ctrl+1 tot Ctrl+4 (op de Mac Cmd+1 tot Cmd+4) zet de cursor in dat veld. Tab gaat naar het volgende veld.
- Typ de waarde en druk Enter (of klik **Log**). Alle gevulde velden worden samen opgeslagen met de tijd van dat moment, dus typ meteen na het aflezen.
- Na het loggen verlaat de cursor het veld vanzelf. Staat de cursor nog in een veld, dan typt Spatie een spatie in plaats van de beurt te wisselen. Druk dan eerst Enter of klik buiten het veld.
- **Hartslag** (vingerklem of horloge): 30 tot 220. De camera-schatting op dat moment wordt erbij bewaard, zodat je ziet hoe goed de camera klopt.
- **SpO2**: 70 tot 100.
- **Bloeddruk**: boven 70 tot 260 en onder 35 tot 160, en boven moet groter zijn dan onder. Typ `124/81`, `124 81` of `124,81`.
- **Huidweerstand** (multimeter op 20M): typ het getal dat de multimeter toont, in MOhm (0,001 tot 20, komma of punt). Het programma rekent het om naar geleiding in microSiemens (G = 1/R, dus 2 MOhm is 0,5 uS) en toont dat als baan **GSR**. Toont de multimeter alleen `1` (boven bereik), typ dan `OL`. Dat wordt 20 MOhm (0,05 uS). Zweet je meer, dan daalt de weerstand en stijgt de geleiding. De ruwe MOhm-waarde staat in `extern.csv`.

**Typfouten:** onmogelijke waarden worden geweigerd en het veld blijft staan om te verbeteren.

**Een verkeerd getal dat toch is opgeslagen:**
- De knop **Ongedaan** verwijdert de laatste invoer.
- In het tabblad **Extern**: dubbelklik op een rij (of kies een rij en klik "Waarde wijzigen") om het getal te verbeteren. "Verwijderen / herstellen" haalt een rij uit de grafiek en zet hem terug.
- De oorspronkelijke waarde blijft altijd bewaard in `extern.csv` (kolommen `status` en `oorspronkelijk`) en elke wijziging staat in `markers.csv`.
- Corrigeren kan alleen tijdens de sessie. Terugkijken met `--bekijk` toont de punten en de regels in de tijdlijn.

**Meetellen in de vergelijking:** externe metingen tellen mee. Een invoer hoort bij de vraag waarin je hem typt, en bij de laatste vraag tot de volgende begint of tot 45 seconden na het einde van het antwoord. Staan er meerdere invoeren bij één vraag, dan wordt het gemiddelde gebruikt (voor huidgeleiding het gemiddelde van de geleiding). Zonder invoer bij een vraag telt die meting voor die vraag niet mee. Typ dus bij elke vraag minstens één keer, vooral bij de controlevragen: zonder minstens 2 controlevragen met een invoer is er geen referentie voor die meting. De waarden staan ook in `vragen.csv`.

### Achteraf invullen (als je het tijdens de sessie niet redt)
Je kunt de externe metingen ook na de sessie toevoegen met een CSV-bestand. Maak het in Excel of Numbers en sla het op als CSV (bij een Nederlandse Excel met `;` als scheidingsteken, dat is goed). Voorbeeld: `externe_metingen_voorbeeld.csv`.

```
vraag;hartslag;spo2;bloeddruk;ohm
C1;72;98;120/80;2,0
I1;70;98;119/80;2,1
R1;96;93;150/95;0,6
```

- De eerste regel (de kopregel) is verplicht. Je hebt een kolom **vraag** of **tijd** nodig, plus een of meer van **hartslag**, **spo2**, **bloeddruk**, **ohm**. Een leeg vakje wordt overgeslagen.
- **vraag** is de vraag zoals in de tijdlijn genummerd: `C2` is de tweede controlevraag, `R1` de eerste relevante, `I3` de derde irrelevante. De waarde wordt dan bij die vraag gezet.
- **tijd** is `mm:ss` (de tijd in het programma, zoals in `tijdlijn.txt`, bijvoorbeeld `02:15` of `02:15,5`) of `uu:mm:ss` (de kloktijd, bijvoorbeeld `14:32:10`). Kloktijd wordt omgerekend met de starttijd uit `meta.json`. Dat is alleen nauwkeurig bij sessies die met deze versie zijn opgenomen; bij oudere sessies kan het een paar seconden afwijken.
- Dan voeg je ze toe:
  ```
  python leugendetector3000.py --extern-importeren logs/testJan_<datum>_<tijd> mijn_metingen.csv
  ```
- Het programma controleert elke waarde zoals bij het intypen (dezelfde grenzen). Foute regels worden met de regelnummer gemeld en overgeslagen, de rest wordt wel toegevoegd.
- Daarna zijn `extern.csv`, `vragen.csv` (de externe kolommen) en `tijdlijn.txt` bijgewerkt. Met `--bekijk` zie je de punten in de grafiek en met `--analyse` tellen ze mee in de vergelijking.
- Gebruik je hetzelfde bestand twee keer, dan worden dubbele invoeren overgeslagen.
- **Achteraf verbeteren:** pas een waarde aan in `extern.csv` (of zet `verwijderd` in de kolom `status`) en draai de import nog eens met hetzelfde bestand. Er wordt dan niets dubbel toegevoegd, maar `vragen.csv` en `tijdlijn.txt` worden opnieuw berekend.

## 8. Hoe de vergelijking werkt

1. **Eén getal per meting per vraag:** het antwoordvenster (minimaal 2 s, maximaal 20 s) wordt samengevat, bijvoorbeeld de gemiddelde toonhoogte of het aantal keer knipperen per minuut. Heeft een meting te weinig geldige waarnemingen, dan krijgt die vraag voor die meting geen getal.
2. **Nulpunt:** het gemiddelde van jouw controlevragen. Alleen de controlevragen (C) bepalen dit nulpunt; de irrelevante vragen (I) tellen er niet in mee. Zonder minstens 2 geldige controlevragen en 1 irrelevante vraag verschijnen er geen kleuren.
3. **Afstand in normale schommelingen (z-score):** `z = (waarde van de vraag − gemiddelde controle) / normale spreiding`. De spreiding komt uit hoeveel de waarden binnen de controlevragen en binnen de irrelevante vragen van nature variëren (die twee groepen samen, zodat er meer punten zijn om de schommeling te schatten). Dus: het gemiddelde komt van C, de schommeling van C en I samen. Er geldt een ondergrens: minstens 5% van de referentie, of een vaste minimumwaarde per meting. Voor SpO2 geldt alleen de vaste minimumwaarde (1 procentpunt), omdat 5% van 98 veel te groot is. Het teken van z geeft de richting.
4. **Totaalscore per vraag:** het gemiddelde van de absolute z-waarden van alle metingen, waarbij elke z maximaal als 4 telt, zodat één uitschieter niet alles bepaalt. De score verschijnt pas bij minstens 3 metingen.
5. **Kleur:** groen is zoals bij de controlevragen, geel is een beetje afwijkend en rood is sterk afwijkend (z van 3 of meer).

Metingen die uitstaan (hoofdstuk 9) tellen niet mee. Alle andere ingeschakelde metingen tellen even zwaar mee, ook de externe metingen.

## 9. Instellingen: metingen, beeld en resolutie

**Metingen standaard aan of uit.** Bovenin het script staat `AAN_BIJ_START` met per meting True of False. Een meting op False wordt niet getoond en telt niet mee in de score, maar wordt wel altijd gemeten en opgeslagen. Het vinkjesvenster (Instellingen) geldt alleen tot je het programma sluit.

Standaard uit staan nu: jitter, shimmer (stemtrilling), ademhaling (golf en frequentie), friemelen (snelheid en aandeel) en handgebaren. Die laatste omdat de handen bij dichtbij filmen niet in beeld zijn. Alles anders staat aan, inclusief stemspanning en stemhelderheid, de pupil (experimenteel), gezichtsroodheid, hartslag uit de camera en de externe metingen.

**Verzitten en hand voor gezicht uitzetten (aanbevolen).** In 13 geanalyseerde sessies (302 vragen) was *verzitten* in 301 vragen precies 0 en *hand voor gezicht* in 282 vragen precies 0 (hoogstens 0,30). Ze dragen dus alleen ruis bij. Zet ze uit door in `leugendetector3000.py` bij `AAN_BIJ_START` te zetten:
```
"shift":     False,   # Verzitten /min
"hand_face": False,   # Hand voor gezicht
```
*Schouderbeweging* (`shift_v`) kan aan blijven: die is meestal ook bijna 0, maar kan bij een duidelijke schouderschok wel uitslaan. Je oude sessies hoef je niet opnieuw te verwerken: de metingen staan nog in de bestanden en het terugkijkprogramma laat ze weg zodra ze uit staan. Het terugkijkprogramma, de Excel-export en het opnamevenster volgen deze instelling; `--analyse` niet (zie hoofdstuk 11).

**Indicatoren die bijna altijd 0 zijn.** Uit dezelfde 13 sessies: *blik verticaal* (90% van de waarden onder 0,3 in z-score) en *schouderbeweging* (96%) dragen weinig bij; *friemelen*, *friemelen aandeel* en *handgebaren* geven soms uitschieters tot z = 49 (in de score afgekapt op 4). Het zijn geen fouten, maar ze veranderen weinig aan de totaalscore.

**Spiegelen.** `BEELD_OMDRAAIEN = True` bovenin het script betekent dat het beeld standaard wordt omgedraaid. Het vinkje "Spiegelen (S)" of de toets `s` zet het aan of uit, ook tijdens de sessie. `--flip` of `--spiegel` zet het aan en `--geen-flip` zet het uit, ook als `BEELD_OMDRAAIEN = True` staat. Het bronbeeld wordt omgedraaid, dus ook de analyse en de opname kloppen met wat je ziet. Staat het beeld op zijn kop, gebruik `--rotate 180`.

**Resolutie.** Standaard vraagt het programma 1920x1080 (`CAMERA_RES` bovenin het script). In het statusvak staat bijvoorbeeld "Video 33 fps 1920x1080": zo zie je wat je echt krijgt. Zakt de fps onder ongeveer 20 (de Mac wordt te traag), kies dan lager met `--res 1280x720` of zet `CAMERA_RES = "1280x720"`.

**Spectrogram.** In het script staat `SPEC_FMAX = 17000` (Hz). De iPhone-microfoon geeft niets boven ongeveer 17 kHz. Bij de MacBook kun je tot 24 kHz.

Alle drempels bovenaan het script zijn startwaarden.

## 10. Eerst controleren (niet getest met echte opnames)

- **Beeld:** staat het beeld de goede kant op (spiegelen) en krijg je echt 1920x1080 met voldoende fps?
- **Hoofdrichting:** draai je hoofd naar je eigen links. De grafiek "Hoofd links/rechts" moet dan omhoog. Anders draai je `SIGN` bovenaan sectie 4 van het script om.
- **Spraakdetectie:** komen er toonhoogte-stippen bij stilte, verhoog dan `SPEECH_MARGIN_DB`. Controleer ook of de reactietijd klopt in jouw kamer.
- **Microfoon:** zet het invoervolume hoger (Systeeminstellingen > Geluid > Invoer) en vergelijk de ruisvloer van iPhone en MacBook op het tabblad Stem. Verschijnt de melding "audio loopt achter" in de status, dan komt de audio-analyse niet mee en worden er blokken overgeslagen.
- **Ademhaling** is standaard uit. Zit stil, tel 30 s zelf en vergelijk als je hem aanzet. Hij is onbetrouwbaar tijdens praten.
- **Pupil** is experimenteel. Is de zekerheid laag (kleine iris, weinig contrast), dan wordt de lijn half doorzichtig getekend en telt die waarde niet mee in de vergelijking. Een hogere resolutie helpt.
- **Hartslag uit de camera (rPPG):**
  - Het meet kleurveranderingen van voorhoofd en wangen (blauwe omlijning in het beeld). Controleer dat die vlakken op huid liggen.
  - Het vraagt stil zitten, gelijkmatig licht, een gezicht recht naar de camera en geen hand voor het gezicht.
  - Na ongeveer 10 tot 15 s verschijnt "Hartslag: .. /min (kwaliteit ..)" in het statusvak. Zonder voldoende kwaliteit blijft het "--".
  - **Valideren:** typ de hartslag van je horloge of vingerklem in het externe veld. Doe dat een paar keer en vergelijk met de camera-schatting in `extern.csv`.
  - Beperking: de nauwkeurigheid is hooguit enkele slagen per minuut. Het 15-seconden-venster smeert snelle veranderingen uit. Zwaar gecomprimeerde video (zoals de iPhone via Continuity Camera) geeft een slechter signaal. In `video.csv` staan de drie methodes los (`hr_pos`, `hr_chrom`, `hr_green`) en `hr_q` (kwaliteit 0 tot 1).
- **Gezichtsroodheid:** de gemiddelde a*-waarde (CIELAB, rood-groen) van voorhoofd en wangen, min die van een stukje achtergrond. Hoger is roder. Het telt niet mee bij een hand voor het gezicht of sterke hoofdbeweging. Een camera met automatische belichting of witbalans (ook de iPhone) kan de kleur laten schuiven. Zorg dus voor constant licht en kijk naar verschillen tussen vragen, niet naar de absolute waarde.
- **Eerste testsessie:** neem een korte sessie op, kijk hem terug met `--bekijk` en test `--samenvoegen`.

Een nuttige proef: laat een vriend bewust afwisselend liegen en de waarheid vertellen. Kijk daarna met `--analyse --zonder` of `--alleen` welke metingen echt iets laten zien, en zet de rest uit via `AAN_BIJ_START`.

## 11. Opgeslagen bestanden, terugkijken en analyseren

### Opgeslagen (`logs/<naam>_<datum>_<tijd>/`)
`video.csv`, `audio.csv`, `markers.csv`, `vragen.csv` (ook met de externe waarden per vraag), `extern.csv`, `meta.json`, `samenvatting.txt`, `tijdlijn.txt`, en bij opname `video_1.mp4` met `video_1_tijden.csv` en `audio_1.wav`. Alle metingen staan in de bestanden, ook die je op "uit" hebt gezet.

### Terugkijken
```
python leugendetector3000.py --bekijk logs/testJan_<datum>_<tijd>
```
Dezelfde grafiek met scrollen en zoomen. Links staat een tabblad **Tijdlijn** (klik een regel aan en de grafiek springt naar dat moment) en een lijst met vragen.

### Video en geluid samenvoegen
Tijdens de sessie worden ze apart opgenomen, op dezelfde klok. Voeg ze achteraf samen tot één mp4 met geluid:
```
python leugendetector3000.py --samenvoegen logs/testJan_<datum>_<tijd>
```
Dit maakt `samen_video_1.mp4`. Het rekent de echte beeldsnelheid van de camera en het beginverschil mee. Het vraagt ffmpeg. Loopt het beeld nog steeds iets achter of voor, start dan met `--video-delay 0.2` (of een andere waarde) en test met een klap in de handen.

### Achteraf analyseren
```
python leugendetector3000.py --analyse logs/testJan_<datum>_<tijd>
python leugendetector3000.py --analyse logs/testJan_<datum>_<tijd> --zonder blink,gaze_chg
python leugendetector3000.py --analyse logs/testJan_<datum>_<tijd> --alleen f0,db,alpha
```
**Let op:** `--analyse` (en dus `analyse.csv` en `samenvatting.txt`) negeert `AAN_BIJ_START` en telt alle metingen mee. Wil je dezelfde uitkomst als in het terugkijkprogramma, laat de uitgezette metingen weg:
```
python leugendetector3000.py --analyse logs/testJan_<datum>_<tijd> --zonder shift,hand_face,fidget,fidget_on,hand_move,breath,breath_rate,jitter,shimmer
```

Meerdere sessies van dezelfde persoon samen (de controlevragen vormen dan één referentie):
```
python leugendetector3000.py --analyse logs/sessie_A logs/sessie_B
```
Onderaan staat de gemiddelde afwijking per vraagsoort (controle, irrelevant, relevant). De namen van de metingen staan in de kolomkoppen van `vragen.csv`. Rood en groen is afwijking ten opzichte van de controlevragen. Het resultaat komt in `analyse.csv` in de sessiemap.

## 12. Na het interview: bijsnijden en volledig terugkijken (twee losse programma's)

Het opnameprogramma (`leugendetector3000.py`) is hiervoor niet veranderd. Zijn bestanden blijven precies gelijk, dus oude en nieuwe tests blijven bruikbaar. De twee programma's staan in dezelfde map en maken van een sessie een nieuwe map; de ruwe sessie wordt nooit aangepast.

### Programma 1: nabewerken (`leugendetector_bewerken.py`)
Snijdt het stuk uit waar de vragen echt gesteld worden (van de eerste vraag tot het laatste antwoord, plus 3 seconden marge), zet beeld en geluid samen en voegt externe metingen toe.
```
python leugendetector_bewerken.py logs/testJan_<datum>_<tijd> --uit logs/ExperimentMarijn
python leugendetector_bewerken.py logs/testJan_<datum>_<tijd> --uit logs/ExperimentMarijn --extern metingen.csv
python leugendetector_bewerken.py logs/testJan_<datum>_<tijd> --uit logs/ExperimentMarijn --van 06:10 --tot 10:30
```
- `--van` en `--tot` zijn tijden uit de tijdlijn van de ruwe sessie (mm:ss). Zonder deze opties kiest het programma zelf.
- In de nieuwe map begint de tijd opnieuw bij 0:00. Tijden in je CSV met externe metingen gelden dus voor de nieuwe map (kijk in `tijdlijn.txt`). Per vraag (`C1`, `R2`, `I3`) werkt ook en is makkelijker.
- Externe metingen die vóór de eerste vraag zijn ingevoerd vallen buiten het stuk en worden niet meegenomen. Het programma meldt hoeveel dat er zijn.
- Is er video opgenomen (`Video opnemen` aan), dan komt er `interview.mp4` met beeld en geluid, bijgesneden op hetzelfde stuk. Dit vraagt ffmpeg (`brew install ffmpeg`). Zonder video worden alleen de gegevens bijgesneden.
- `--niet-bijsnijden` houdt de hele sessie, `--geen-media` slaat video en geluid over.

### Programma 2: terugkijken (`leugendetector_terugkijken.py`)
```
python leugendetector_terugkijken.py logs/ExperimentMarijn
python leugendetector_terugkijken.py logs/testJan_<datum>_<tijd>
```
Werkt met de ruwe map en met de bijgesneden map. Tabbladen zoals tijdens de afname: **Tijdlijn, Grafieken, Stem, Resultaten, Vergelijken, Extern, Klassiek**.
- Grafieken: scrollen, zoomen (10 s tot de hele sessie), schuifbalk, "Ga naar vraag" en "Metingen kiezen". Klassiek heeft dezelfde bediening.
- Resultaten: klik een vraag aan voor haar waarden en afwijking per meting. Vergelijken: de matrix metingen x vragen met TOTAALSCORE. "Metingen kiezen" rekent direct opnieuw.
- Extern: alle ingevoerde metingen, en de knop "Externe metingen toevoegen uit CSV..." (zelfde CSV als in hoofdstuk 7). Daarna wordt alles opnieuw berekend.
- Tabellen groter of kleiner: Ctrl/Cmd + plus en min.
- Alleen de tabel in de terminal: `--tekst`.
- Er is geen videoweergave in dit venster; `interview.mp4` open je gewoon in een videospeler, en de tijd uit de tijdlijn is de tijd in die video.

### Externe metingen invullen bij een video (`leugendetector_extern_maken.py`)
Heb je een video van de externe apparaten (vingerklem, bloeddrukmeter, multimeter)? Dan maak je de CSV met metingen zo:
```
python leugendetector_extern_maken.py extern_video.mp4 --map logs/ExperimentMarijn
```
1. Spoel de video naar het moment dat de eerste vraag begint en klik **Synchroniseer**. Vanaf dan loopt de sessietijd mee met de video, ook bij pauzeren, terugspoelen of een andere snelheid.
2. Speel af en typ de waarden die je op dat moment ziet. Enter (of **Log**) slaat alle ingevulde velden op met de huidige tijd. Ctrl/Cmd+1..4 = naar het veld, Esc = afspelen/pauze, Ctrl/Cmd+pijltjes = 5 s terug/vooruit (met Shift 1 s). Dubbelklik op een rij = de video springt daarheen.
3. Elke invoer wordt direct opgeslagen in `extern_video_metingen.csv` (andere naam met `--uit`). Sluit je het programma, dan ga je er later mee verder.
4. Voeg die CSV toe met `leugendetector_bewerken.py ... --extern extern_video_metingen.csv`, of in het terugkijkprogramma op het tabblad **Extern**.

Geef bij stap 1 dezelfde sessiemap op (`--map`) als waarmee je de CSV daarna toevoegt: de tijden in de CSV zijn gerekend vanaf de eerste vraag in die map (ruw of bijgesneden). Heb je nog geen map, gebruik dan `--sync-tijd 00:03` in plaats van `--map`.

### Antwoordvakken verslepen en vragen verwijderen (in het terugkijkprogramma)
Staat een antwoordvak scheef (de volgende vraag valt er net in, of het eind van het antwoord mist), of heb je een vraag te veel ingevoerd? Dat pas je aan op het tabblad **Grafieken** (dit werkt ook op de ruwe map):
1. Kies een vraag in de keuzelijst bovenaan ("Kies een vraag..."), of klik een vraag aan op het tabblad Resultaten. De grafiek springt erheen en het antwoordvak staat als **blauw vlak** in de grafiek.
2. **Verslepen:** sleep de blauwe randen (begin of eind) of het hele vlak. Of typ de tijden bij *Start* en *Eind*. Na het loslaten worden de waarden van die vraag opnieuw berekend; Resultaten en Vergelijken volgen direct (een vraag met aangepast vak krijgt een * in Vergelijken).
3. **Terugzetten:** "Herstel origineel vak" zet het vak en de oorspronkelijke waarden terug.
4. **Vraag verwijderen:** kies de vraag en klik "Vraag #N verwijderen". Dezelfde knop zet hem terug. De vraag telt dan niet meer mee, maar blijft in `vragen.csv` staan, zodat de nummers C1, C2, R1... gelijk blijven.

Wat er op schijf gebeurt: eenmalig komt er een kopie `vragen_origineel.csv`; je aanpassingen staan in `antwoordvakken.csv` en `verwijderde_vragen.csv`; `vragen.csv`, `analyse.csv` en `samenvatting.txt` worden bijgewerkt (dus `--analyse` klopt ook). Het opnameprogramma en de ruwe metingen (`video.csv`, `audio.csv`, `markers.csv`) blijven onaangetast.

Goed om te weten:
- Het opnieuw berekenen gebruikt dezelfde regels als tijdens de sessie. De uitkomst kan een paar procent verschillen van wat de sessie zelf gaf, doordat het eerste of laatste beeldje of geluidsblokje anders valt. Op jouw testdata was het verschil bij ongewijzigde vakken bijna overal onder de 4%.
- *Reactietijd* en *lengte reactie* hangen aan het eerste woord en veranderen niet als je het vak verschuift. De pupil wordt niet opnieuw berekend.
- Een vak kan 0,5 tot 20 seconden zijn. Een vraag zonder antwoord (nooit op Spatie gedrukt) heeft geen vak, maar kan wel verwijderd worden.
- Past een vak niet meer bij de externe metingen, dan volgen die mee: ze worden opnieuw aan de vragen gekoppeld.
- Doe de aanpassingen bij voorkeur in de definitieve map. Bijsnijden met `leugendetector_bewerken.py` neemt de bijgewerkte `vragen.csv` mee.

### Geluid van de externe video erbij zetten (`leugendetector_geluid_toevoegen.py`)
Is het geluid van het interview alleen opgenomen in de video van de externe metingen (het WhatsApp-filmpje)? Dan haal je dat geluid eruit en leg je het in de sessiemap, op de juiste tijd:
```
python leugendetector_geluid_toevoegen.py logs/ExperimentLogs/ExperimentMarijn ~/Downloads/FilmpjeMarijn.mp4 --metingen metingen/Marijn.csv
```
- `--metingen` is dezelfde CSV als bij het invullen van de externe metingen (`--uit` van `leugendetector_extern_maken.py`). Daarnaast staat `Marijn.csv.sync.json` met het synchronisatiemoment. Je hoeft dus niet opnieuw te synchroniseren, ook niet als de map daarna is bijgesneden: het programma rekent dat zelf mee en meldt het.
- Zonder die CSV: `--sync-tijd 02:10=00:03` (op videotijd 2:10 begint de eerste vraag, die in de map op 0:03 staat).
- Resultaat: `audio_extern.wav` in de sessiemap. Staat er een `interview.mp4`, dan komt er ook `interview_met_extern_geluid.mp4` bij.
- In het terugkijkprogramma verschijnt op het tabblad **Grafieken** de knop "Geluid afspelen vanaf het midden van de grafiek". Een rode lijn loopt mee en de grafiek scrollt mee. Klik nog een keer voor pauze.
- Je hebt ffmpeg nodig (`brew install ffmpeg`).
- Klopt het geluid niet precies bij de grafiek, dan was het synchronisatiemoment bij het invullen niet precies de start van de eerste vraag. Doe dan stap 2 van "Externe metingen invullen bij een video" opnieuw met een nieuwe CSV-naam.

### Synchronisatie van de externe metingen bijstellen (in het terugkijkprogramma)
Lopen de externe metingen (en het externe geluid) een beetje voor of achter op de grafiek? Stel dat bij, zonder opnieuw invullen:
1. Open de sessie met `leugendetector_terugkijken.py` en ga naar het tabblad **Extern**.
2. Typ onderaan bij *Synchronisatie* hoeveel seconden alles moet verschuiven (**+ = later** in de grafiek, **- = eerder**) en klik **Toepassen**.
3. De externe metingen en het geluid (`audio_extern.wav`) schuiven samen, de externe waarden per vraag worden opnieuw berekend en alle tabbladen verversen. Luister met de knop op **Grafieken** of het nu klopt.

Het getal is altijd t.o.v. het begin (hoe het bij het invullen was), dus je telt niet bij elkaar op: staat er +2 en je typt +3, dan is het totaal +3. Met 0 zet je alles terug. De originelen blijven bewaard als `extern_origineel.csv` en `audio_extern_origineel.wav`. Een meting die door een verschuiving vóór het begin van de sessie zou vallen, wordt weggelaten en komt terug als je de verschuiving verkleint.

### Vergelijken oorspronkelijk en exporteren naar Excel
- Het tabblad **Vergelijken oorspronkelijk** (laatste tabblad) toont de vergelijkingstabel zoals die tijdens de sessie was: zonder aangepaste antwoordvakken en zonder verwijderde vragen. Zo zie je meteen wat je aanpassingen veranderen. De externe metingen horen hier bij de oorspronkelijke vakken. "Metingen kiezen" werkt op beide tabbladen.
- Zowel **Vergelijken** als **Vergelijken oorspronkelijk** hebben een knop **Exporteer naar Excel...**. Je kiest waar je het bestand opslaat (standaard in de sessiemap: `vergelijking.xlsx` of `vergelijking_oorspronkelijk.xlsx`).
- In het Excel-bestand staan drie bladen: **Vergelijking** (de tabel met dezelfde groen/geel/rode kleuren, echte getallen, vaste kopregel en kolom), **Vragen** (per vraag: soort, notitie, antwoordduur, totaalscore, of hij meetelt, en of hij is aangepast of verwijderd) en **Uitleg** (hoe je de kleuren leest).
- Excel-export heeft het pakket openpyxl nodig. Staat dat nog niet in je omgeving: `pip install openpyxl` (met de `.venv` actief).

### De soort van een vraag wijzigen (C, R of I)
Heb je tijdens de afname per ongeluk de verkeerde soort gekozen? In het terugkijkprogramma, tabblad **Grafieken**: kies de vraag in de keuzelijst (of klik hem aan op het tabblad Resultaten) en klik **Soort wijzigen (C/R/I)...**. De vergelijking, de kleuren in de grafiek en de tijdlijn passen zich meteen aan. Het opgeslagen resultaat staat in `vraagsoorten.csv` en in `vragen.csv`; `markers.csv` blijft zoals het was. Het tabblad **Vergelijken oorspronkelijk** blijft de soorten van tijdens de sessie tonen. Let op: de nummering in een CSV met externe metingen per vraag (C1, I2, enz.) volgt de nieuwe soorten.

Zonder venster kan het ook met één commando (zelfde opslag): `python leugendetector_vakken.py logs/ExperimentLogs/ExperimentTim --soort 8=C`. Verder: `--verwijder 5`, `--terugzetten 5` en `--vak 5=408.5-412.5` (antwoordvak in seconden); je mag opties combineren en herhalen.

### De soort van een vraag achteraf wijzigen (`leugendetector_soort_wijzigen.py`)
Verkeerde soort (C, I of R) aangeklikt tijdens de sessie? Met één opdracht verander je die:
```
python leugendetector_soort_wijzigen.py logs/ExperimentLogs/ExperimentTim 8 C
```
(map, vraagnummer, nieuwe soort: C = controle, I = irrelevant, R = relevant.) Tijdlijn, vergelijking en analyse worden opnieuw gemaakt. De eerste keer komt er een kopie van de oude bestanden in `backup_voor_soortwijziging`. Terugzetten kan door dezelfde opdracht met de oude soort. Let op: externe metingen die je per vraag hebt ingevuld (C1, R2...) krijgen andere nummers; heb je ze al toegevoegd, dan blijven die metingen zoals ze zijn.
