# VOR Analyzer — Tornado Laboratori

Analizzatore VOR dedicato su SDR (LibreSDR/Pluto via pyadi-iio), pensato per
riprodurre la misura dello strumento R&S con opzione Avionics: **Signal
Summary**, **Result Summary (VOR)** e **Modulation Spectrum** pulito.

## Misure (Result Summary)
- **30 Hz AM** — profondità di modulazione del 30 Hz variabile + frequenza
- **9.96 kHz AM** — profondità della sottoportante (misurata su tutto il cluster Bessel, FM β≈16) + frequenza
- **30 Hz FM** — deviazione della sottoportante + frequenza recuperata
- **Voice/Ident** — profondità + frequenza del tono dominante in banda fonia
- **FROM Phase** — radiale (confronto di fase dei due 30 Hz; CVOR/DVOR)
- **Signal Summary** — RF Frequency, Carrier Offset, RF Level

## Catena di ricezione pulita
1. **Offset tuning**: RX sintonizzata 50 kHz sotto la portante → il segnale
   evita il DC spur / fuga di LO dell'AD9361.
2. **Rimozione spur**: sottrazione della media (il segnale a +IF ha media nulla,
   quindi si toglie solo lo spur statico, non la portante).
3. **Downconversion** dell'offset a banda base + **decimazione a 31.25 kSPS**
   (1 MHz / 32) con anti-alias piatto sull'intera banda VOR (→ il cluster 9960
   non viene attenuato).
4. **Cattura 1 secondo contiguo** → FFT coerente (RBW ~1 Hz) = fondo basso.
5. **Finestra Blackman-Harris** per il display (lobi −92 dB → niente code di
   leakage, fondo piatto).
6. Misure via **DFT a singolo bin / Parseval** (ampiezze e frequenze precise).

Sul banco sintetico (SNR 30 dB, spur DC, IF offset) il fondo è ~−84 dBc con
profondità accurate (30.00%/30.00%, dev 479.7 Hz).

## Uso
```bash
pip install numpy scipy PySide6 pyqtgraph pyadi-iio
python app.py
```
1. **Scansiona USB** → seleziona il contesto della Libre → **Ch1/Ch2** → **Connetti**
2. Imposta **RX LO**, togli l'**AGC** e fissa un **gain** (misura più ripetibile)
3. **Avvia** (aggiornamento ogni ~1 s)

## Display e controlli
- **Finestra scorrevole**: misura su 1 s aggiornata ~4 volte/s (fluida, non a scatti); slider **Smooth** per il video-averaging della traccia.
- **Riferimento portante**: linea a 0 dBc + marker sui picchi 30 Hz e 9960.
- **Scala**: Y top/bottom (dBc) e X max (Hz) regolabili.
- **FROM/TO**: commuta la lettura del bearing (TO = FROM + 180°).
- **Maschere (limit line)**: spezzate freq/dBc valutate in tempo reale sulla traccia,
  con banner **PASS/FAIL** e punti di violazione evidenziati. Tipo *upper* (limite
  spurie/rumore: la traccia deve stare sotto) o *lower* (presenza toni attesi: sopra).
  Editor con tabella punti, preset VOR, salvataggio/caricamento JSON. La maschera
  "Limite spurie" di default lascia passare i toni (30 Hz, 1020, cluster 9960) e
  segnala la "montagna" di intermod quando l'RX va in saturazione.

### Loopback / generatore
Imposta TX LO sulla stessa frequenza, radiale e ident, **Trasmetti** (buffer
ciclico, si ricarica al volo cambiando radiale/ident). Per togliere l'offset di
fase del percorso: trasmetti una radiale nota, premi **Azzera su Tx**.

Il campo **TX max (prot. RX)** impone un tetto al guadagno di trasmissione: in
loopback diretto su cavo il TX entra nell'RX della Libre, e questo limite evita
di superare il livello che danneggerebbe il front-end RX (default −20 dB,
conservativo; alzalo solo con cognizione del tuo cablaggio/attenuazione).

⚠ Trasmissione solo in cavo / carico fittizio / camera schermata: 108–118 MHz
sono frequenze aeronautiche protette.

## File
- `vor_dsp.py` — front-end + misura (cuore del progetto)
- `vor_gen.py` — generatore VOR per loopback
- `backend.py` — pyadi-iio (scan USB, canale, cattura 1 s) + backend simulato
- `worker.py` — thread di acquisizione/misura
- `gui.py` / `app.py` — interfaccia e avvio

## Aggiornamento: decoder ident + suite di misure
- **Decoder ident Morse robusto** (`morse.py`): inviluppo del tono ident a 100 Hz
  accumulato su ~25 s, stima robusta del dit (despeckle + percentile), gestione dei
  tre gap, e voto sulla **parola piu' frequente** (l'ident vero si ripete, i
  frammenti ai bordi no). L'ident decodificato compare nella riga "VOR ident".
  Validato 12/12 ident (incl. IU2VUN) fino a SNR ~8 dB.
- Il generatore emette **un ident per buffer seguito da silenzio** (come un navaid
  reale): niente tiling/tagli. Il buffer TX viene dimensionato sull'ident
  (secondi interi, per la coerenza dei toni sul loop ciclico).
- **Suite di misure**: THD del 30 Hz; statistiche di **stabilita' della radiale**
  (media circolare, sigma, pk-pk su finestra mobile) con grafico di trend.

## Supporto SDR Ettus Research (USRP)
Oltre a pyadi-iio (Pluto/LibreSDR) è disponibile il backend **UHD** per le USRP.
Nel selettore "Backend" scegliere **UHD (Ettus USRP)**; in "URI" inserire i
device-args UHD (es. `type=b200`, `addr=192.168.10.2`, oppure vuoto per auto) e
usare "Scansiona" per rilevarle. Richiede UHD con i bindings Python installati:
`sudo apt install uhd-host python3-uhd` (oppure build da sorgente). Il TX ciclico
è emulato con un thread che ritrasmette in loop il buffer (UHD non ha il cyclic
buffer di libiio). Il gain TX dell'app (0 = max, valori negativi = più debole)
viene mappato sul range di gain positivo della USRP.
