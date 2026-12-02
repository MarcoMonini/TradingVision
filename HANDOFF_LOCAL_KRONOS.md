# Handoff per la sessione locale — Strada 9, Kronos zero-shot

Questo file è per la sessione di Claude Code che gira **sulla macchina dell'utente**: contiene tutto
quello che serve per lanciare le misure della strada 9 senza fermarsi, verificare le ipotesi rimaste
aperte e scrivere i risultati. La sessione cloud che ha scritto il codice (2026-12-01/02) non poteva
farlo: il proxy bloccava huggingface.co e lo store `data/` non c'era.

Prima di tutto leggi, nell'ordine: `CLAUDE.md`, `HANDOFF.md` §23 (lo stato di questo lavoro) e §19
(le otto strade già chiuse, stesso stile di criterio), il docstring di `src/tradingvision/kronos.py`
(il protocollo) e quello di `src/tradingvision/kronos_net.py` (il port).

---

## 0. Cosa chiedere all'utente all'inizio, una volta sola

L'utente vuole che dopo l'avvio tu **non ti fermi fino ai risultati**. Chiedi quindi subito, in un
solo messaggio, solo ciò che non puoi verificare da te:

1. **La data di fine dei dati di pre-training dichiarata nel paper** (arXiv 2508.02739, sezione dati o
   appendice), se l'utente ce l'ha o se arxiv.org è raggiungibile da qui (allora leggila da te e non
   chiedere). Serve solo come controllo incrociato: il codice usa la data del commit dei pesi sull'hub.
2. **La finestra di misura**: il default è "dal giorno dopo il commit dei pesi sull'hub" (probabile
   ~2025-08, circa 16 mesi). L'utente aveva proposto "gli ultimi 8 mesi" (`--start 2026-04-01`). Il
   default dà più potenza ed è comunque fuori dal training; proponi il default, usa gli 8 mesi solo se
   l'utente li preferisce. **La scelta va fatta prima di vedere qualunque IC.**
3. **Se c'è una GPU NVIDIA** e se si può installare un torch CUDA nel venv (vedi §2). Su Mac non serve
   chiedere: `--device auto` usa MPS.
4. **Il permesso di commit e push** sul ramo `claude/serene-faraday-gsd0np` alla fine (e se aprire una
   PR verso `main`).

Tutto il resto lo verifichi da te.

---

## 1. Stato del ramo

- Ramo: `claude/serene-faraday-gsd0np`, commit `7d8e467` più quello che contiene questo file.
  `git fetch origin claude/serene-faraday-gsd0np && git checkout claude/serene-faraday-gsd0np`.
- File nuovi:
  - `src/tradingvision/kronos_net.py` — la metà d'inferenza di Kronos portata (stessi nomi di parametro
    dei checkpoint, state dict strict), lettore safetensors proprio, download dall'hub in HTTPS con
    `urllib`, generazione con KV-cache esatta e prompt condiviso fra i percorsi, `nll`.
  - `src/tradingvision/kronos.py` — lo studio: `--bench`, `--power`, `--nll`, `--run`, `--null`,
    `--report`.
  - `tests/fixtures/kronos/` — modello e tokenizer minuscoli a pesi casuali scritti da upstream
    (commit `67b630e`) con le uscite di upstream (`expected.npz`); `make.py` li rigenera;
    `compare_real.py` confronta il port con upstream **sui pesi veri** (§3, passo 3).
  - `tests/test_selfchecks.py` — due test nuovi (`test_kronos_net_selfcheck`, `test_kronos_selfcheck`),
    ciascuno in un sottoprocesso per torch.
- Nessuna dipendenza nuova, `uv.lock` invariato. Verificato in cloud: ruff, black, 70 test (tutti tranne
  il self-check di `swing`, lento e non toccato), ogni modalità della CLI su uno store sintetico.

---

## 2. Preparazione della macchina

```bash
uv sync
uv run pytest -q tests/test_selfchecks.py -k kronos
uv run ruff check . && uv run black --check .
```

- **torch.** Su Linux `pyproject.toml` forza la ruota CPU (`[tool.uv.sources]`, indice
  `pytorch-cpu`). Con una GPU NVIDIA: installa nel venv un torch CUDA della stessa versione
  (`uv pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu126`, o la cu della
  macchina) **senza toccare `pyproject.toml`/`uv.lock`**, poi ricorda che un `uv sync` successivo lo
  riporta a CPU. Su macOS la ruota PyPI ha già MPS. Controllo: `uv run python -c "import torch;
  print(torch.cuda.is_available(), torch.backends.mps.is_available())"`.
- **Rete.** Servono `huggingface.co` (API e `resolve/`, che reindirizza a un CDN: `cas-bridge.xethub.hf.co`
  o `cdn-lfs*.hf.co`) e `data.binance.vision` per lo store.
- **Store.** Se `data/` esiste già (lo store con le colonne taker del 2026-10-08), aggiornalo; se non
  esiste, il primo scaricamento delle 15 `SYMBOLS` ha preso ~1.240 s e 437 MB:

```bash
uv run python -m tradingvision.data.binance
```

  Se `load` rifiuta un file per barre fuori griglia, è il caso del §22 di HANDOFF:
  `uv run python -m tradingvision.data.binance --symbols BTC ETH BNB LTC`.
- **Risorse.** RAM: 8 GB bastano (pesi di base 0,4 GB, cache a batch 8 qualche centinaio di MB), 16
  comodi. Disco: ~2 GB liberi oltre allo store (pesi ≤ 0,5 GB in `data/kronos/hub/`, percorsi salvati
  qualche centinaio di MB in `data/kronos/<run>/`). `data/` è gitignored: niente di tutto ciò va
  committato.

---

## 3. Le misure, in ordine, senza fermarsi

Lancia i passi lunghi in background con un log, e controllali senza bloccare la sessione:

```bash
mkdir -p logs && uv run python -m tradingvision.kronos --run > logs/kronos-run.log 2>&1 &
```

Su CPU **non** lanciare due passi pesanti in parallelo: torch usa già tutti i core, il parallelo non
accorcia niente. Su GPU puoi sovrapporre `--nll` e `--run`. `--power` e `--report` sono leggeri.
Tutti i passi riprendono da dove si erano fermati (un file per asset e mese, o per asset per `--nll`);
uno stamp JSON rifiuta una directory costruita con altri parametri.

Se la finestra non è il default, passa **lo stesso `--start`** (e `--end`, se usato) a **ogni** comando,
`--report` compreso: fold, ρ_min e nullo dipendono da quella data.

| Passo | Comando | Cosa verifica | Tempo stimato (small, 4 vCPU) |
|---|---|---|---|
| 1 | `--bench` | download dei pesi, data dell'hub, velocità reale; stampa le ore di ogni modalità | 1-2 min |
| 2 | `--power` | se il criterio può vedere un IC pari a ρ_min sulla finestra disponibile | minuti |
| 3 | `compare_real.py` | il port uguale a upstream sui pesi veri | minuti |
| 4 | `--nll` | memorizzazione: il divario reale/specchiato attorno alla data d'inizio | ~0,6 h |
| 5 | `--run` | i percorsi a ogni origine del periodo | ~2,3 h (16 mesi) |
| 6 | `--null` | gli stessi percorsi su candele specchiate, fold 1, semi 0 1 2 | ~1,7 h |
| 7 | `--report` | tutte le tabelle | secondi |

I tempi sono misurati in cloud su 4 vCPU con modelli a pesi casuali delle stesse dimensioni (0,67 s
per origine per small a batch 8, 0,12 s per finestra di loss); mini è ~2,5 volte più veloce, base
~2,5 volte più lento. Un desktop a 8 core o un Apple M dovrebbe dimezzarli; una GPU NVIDIA li porta
sotto l'ora (lì alza `--batch` a 32-64). `--bench` dà i numeri veri: se proietta più di ~12 ore per
small su CPU, dillo all'utente prima di proseguire.

### Passo 3 — il port sui pesi veri

```bash
git clone https://github.com/shiyu-coder/Kronos ../Kronos && git -C ../Kronos checkout 67b630e
```
```bash
uv run --no-project --with torch --with numpy --with pandas --with pyarrow --with einops --with huggingface_hub --with safetensors --with tqdm python tests/fixtures/kronos/compare_real.py ../Kronos small
```

Deve stampare token uguali, logit e generazione entro 1e-3 e `the port equals upstream on
NeoQuasar/Kronos-small`. Se fallisce, **fermati e correggi il port** prima di `--run`: ogni numero
dopo sarebbe di un modello diverso da Kronos. Il clone di upstream sta fuori dal repository e non va
committato.

---

## 4. Ipotesi della sessione cloud da verificare, e cosa fare se cadono

| # | Ipotesi | Dove si verifica | Se è falsa |
|---|---|---|---|
| 1 | L'endpoint `https://huggingface.co/api/models/{repo}/revision/{rev}` restituisce `sha` e `lastModified` (`kronos_net.info`) | passo 1 | Correggi `info`/`start_of` sul JSON reale; nel frattempo `--start` aggira |
| 2 | Ogni repo ha `config.json` + `model.safetensors` (formato di `PyTorchModelHubMixin`) | passo 1 | Se c'è solo `pytorch_model.bin`: aggiungi in `fetch`/`load_dir` il ramo `torch.load(..., weights_only=True)` |
| 3 | Le chiavi dello state dict coincidono con il port (strict) e le chiavi extra della config (dropout, `beta`, `gamma`, …) finiscono in `**_dropouts`/`**cfg` | passo 1 (un errore `load_state_dict` lo dice) | Allinea i nomi nel port, **mai** `strict=False` |
| 4 | `s1_bits == s2_bits` nel tokenizer (upstream lo presuppone in `indices_to_bits`) | passo 1 (assert in `Tokenizer`) | Se diversi, upstream stesso è incoerente: segnalalo all'utente |
| 5 | Configurazioni dedotte dai conteggi di parametri: d 256/4 strati (mini), 512/8 (small), 832/12 (base) | `compare_real.py` le stampa | Solo documentazione: correggi il docstring di `kronos_net` |
| 6 | Il port è uguale a upstream sui pesi veri, non solo sulla fixture | passo 3 | Fermati, correggi, rilancia la fixture (`make.py`) se cambia la semantica |
| 7 | La data del commit dei pesi è ≥ la fine dei dati di training, e dopo di essa non c'è memoria | passo 4 e la data del paper | Regola qui sotto |
| 8 | 0,67 s per origine su 4 vCPU per small | passo 1 | Solo tempi |
| 9 | Il criterio vede ρ_min sulla finestra (potenza) | passo 2 | Regola qui sotto |
| 10 | Kronos legge solo OHLCV + amount + orologio; `amount` = `quote_volume` | verificato nel codice di upstream | — |
| 11 | `auto_regressive_inference` restituisce la media dei percorsi | verificato nel codice di upstream (`np.mean(preds, axis=1)`) | — |

**Regola per la memorizzazione (passo 4), fissata prima di vedere gli IC.** `--nll` stampa il divario
(loss sulle specchiate − loss sulle reali) per trimestre dal 2019 e "year before" contro "after".
Se il divario dopo l'inizio è più basso dell'anno prima di oltre due errori, o la serie trimestrale
mostra uno scalino **dopo** la data dell'hub, sposta `--start` alla fine del trimestre in cui il
divario si stabilizza, scrivilo in HANDOFF e rilancia `--run`/`--null` con quel `--start` (le
directory restano valide: i file sono per mese e le origini non dipendono da `--start`). Se la data del
paper è successiva a quella dell'hub, vale la più tarda.

**Regola per la potenza (passo 2).** Se a "1 rho_min" la colonna `passes` è sotto ~0,3 per tutti gli
orizzonti, il test non può vedere l'effetto minimo che pagherebbe la commissione: dillo all'utente con
la tabella, ma **lancia comunque** `--run` (un IC molto sopra ρ_min si vedrebbe, e il risultato negativo
va scritto comunque). Non cambiare il criterio dopo.

---

## 5. Il protocollo (non si cambia dopo aver visto un numero)

- Universo e periodo: 13 `TRADABLE`, 15m, `FOLDS` = 4 fold uguali fra l'inizio e la fine dello store.
- Origini: una ogni 48 barre (`STRIDE`), la barra la cui chiusura cade su un confine di 12 ore, con 464
  barre di contesto e 48 dopo tutte presenti. 464 + 48 = 512: la finestra non scorre mai.
- Campionamento: Kronos-small, T 1,0, top-p 0,9, 16 percorsi, uniformi per origine con seme
  (simbolo, timestamp): un percorso non dipende dal batch.
- Punteggi: `mu` (log-rendimento medio dei percorsi) e `pup` (quota sopra − 0,5), a h = 12/24/48;
  target: log-rendimento vero a h.
- IC: rank per asset e fold, standardizzato, messo in comune (`flow.rank_ic`), errore sui blocchi
  d'orologio.
- **Criterio**, per punteggio e h: in ognuno dei 4 fold |IC| > 2 errori e |IC| > ρ_min =
  2·FEE/(0,8·σ·√h) (σ = dispersione media a 15m nei 365 giorni prima dell'inizio), stesso segno.
- Accanto, senza decidere niente: RSI 12 e rendimento passato a h; IC parziale al netto dei due;
  soldi (segno di `mu` tenuto h barre al netto di 2·FEE, tutti i trade e decimo più alto con soglia
  causale); dimensione (dispersione dei percorsi contro |rendimento|, confrontata con la volatilità
  realizzata del giorno prima); nullo sulle candele specchiate.
- Modelli diversi da small (mini, base) sono **secondari**: si possono lanciare dopo, per completezza,
  con `--model mini|base`, ma il verdetto della strada è quello di small. Se li lanci, riportali tutti.

---

## 6. Dopo il `--report`: dove scrivere i risultati

Il progetto tiene la memoria nei docstring e in HANDOFF; i commit si leggono come una sequenza di
misure.

1. **Docstring di `kronos.py`**, sezione "What it found": data dell'inizio e come è stata decisa, numero
   di origini per fold, la tabella IC ± errore per fold di `mu`/`pup`/riferimenti/parziali/dimensione,
   il verdetto, i soldi, il nullo, la memorizzazione, la potenza, i tempi reali. Numeri, non aggettivi.
2. **`kronos_net.py`**: le configurazioni reali dei checkpoint e l'esito di `compare_real.py`.
3. **`HANDOFF.md` §23**: sostituisci "numeri non presi" con i numeri e la conclusione, come §19.
4. **`swing_dataset_schema.html`** (italiano): la riga della strada 9 nella tabella dei tentativi, con il
   numero che la decide.
5. **`CLAUDE.md`**: se la strada si chiude, una riga nel paragrafo di `false_alarms.html`/§19 ("route 9,
   Kronos zero-shot: …"); il +0,116 / +0,126 di `rsi_centered` resta una discrepanza aperta (§19,
   strada 5), non toccarla qui.
6. Controlli e commit:

```bash
uv run ruff check . && uv run black --check . && uv run pytest -q
```

   Soggetto del commit nello stile del progetto, cioè la misura: per esempio "Kronos zero-shot: the
   IC of its paths is +0.0xx at 48 bars, under rho_min in N of 4 folds". Le righe di attribuzione
   indicate dalla sessione vanno in fondo al messaggio. Push sul ramo
   `claude/serene-faraday-gsd0np`; la PR solo se l'utente l'ha chiesta.
7. **Cancella questo file** (`HANDOFF_LOCAL_KRONOS.md`) nel commit dei risultati: il suo contenuto
   durevole vive in HANDOFF §23 e nei docstring.

---

## 7. Cosa segue, secondo l'esito

- **Il criterio passa** per almeno una riga (punteggio, h): prima di dirlo, controlla che il nullo sia
  a zero, che l'IC parziale resti, e che i soldi siano positivi al netto. Poi: paper trading con il
  test per scommessa di `sequential.py`, scritto prima di guardare; poi i punti 2-4 dell'analisi
  (volatilità dai percorsi, label Monte Carlo su `swing_leg_target`, hidden state come encoder).
- **Il criterio non passa**: la strada 9 si chiude come le otto del §19. Se però la riga "|y| ~ disp"
  batte "|y| ~ rv" in ogni fold, segnalalo: è il punto 2 (volatilità), utile alla strada 5 e agli stop
  anche senza segno.

---

## 8. Problemi prevedibili

- `SystemExit: ... was built with other parameters`: lo stamp. Non aggirarlo; cancella la directory in
  `data/kronos/` o passa un altro `--out`.
- `the hub gave no commit date: pass --start`: l'API non ha dato `lastModified` (ipotesi 1).
- `N run directories match`: in `data/kronos/` ci sono run con commit diversi dei pesi (l'hub è stato
  aggiornato fra due lanci). Tieni quella del `--run` corrente.
- MPS: se un'operazione non è supportata, `PYTORCH_ENABLE_MPS_FALLBACK=1` o `--device cpu`.
- Memoria GPU: abbassa `--batch`.
- Store fuori griglia: §22 di HANDOFF.
