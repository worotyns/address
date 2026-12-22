<div align="center">

# address-extract

**Pull names, phone numbers and structured postal addresses out of arbitrary text.**

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%2B-3776AB.svg)
![Model](https://img.shields.io/badge/model-2.3%20MB-success.svg)
![Speed](https://img.shields.io/badge/speed-2--4%20ms%20%2F%20text-orange.svg)
![Inference](https://img.shields.io/badge/inference-NumPy%20or%20pure%20JS-013243.svg)
![Browser](https://img.shields.io/badge/browser-pure%20JS%20%C2%B7%202.8%20MB%20%C2%B7%20offline-brightgreen.svg)
![Tests](https://img.shields.io/badge/tests-46%20passed-brightgreen.svg)

Free text · footers · forms · JSON · JSON-LD · mixed blobs — no LLM, no PyTorch at inference, runs locally on CPU.

</div>

---

## 💡 Inspired by webxtract

This project started from — and is inspired by — **[taehnkim/webxtract](https://github.com/taehnkim/webxtract)** by Tae Kim: a tiny ~98 KB GBDT extractor that pulls
title, authors, date and body out of raw HTML in milliseconds, with zero runtime dependencies and no LLM.

> **webxtract:** *"Extract title, authors, publication date, and clean article body from raw HTML in ~4.6 ms. Zero runtime dependencies · No jsdom · No LLM."*

We borrowed the philosophy — **a small model with engineered/hashed features, deterministic post-processing and no LLM** — and applied it to a different job:
**teleaddress data** (names, phones, structured postal addresses) from **arbitrary text**, not HTML. The result is a 2.3 MB hashed-feature CRF tagger in pure NumPy.
Big thanks to webxtract for the inspiration — go give it a star ⭐.

---

## ✨ What it does

Paste this:

```text
Acme Sp. z o.o.
ul. Marszałkowska 12/3
00-001 Warszawa
tel. +48 22 123 45 67, kom. 601 234 567
```

Get this:

```json
[
  {
    "firstName": null,
    "lastName": null,
    "phoneNumber": "+48221234567",
    "phoneNumbers": ["+48221234567", "+48601234567"],
    "phoneCountryCode": "+48",
    "phoneType": "landline",
    "street": "Marszałkowska",
    "house": "12",
    "flat": "3",
    "postCode": "00-001",
    "zipCode": "00-001",
    "city": "Warszawa",
    "region": null,
    "country": "Poland",
    "countryCode": "PL"
  }
]
```

- **One tiny model** — 2.3 MB on disk, 1.28 M parameters, pure NumPy runtime.
- **Fast** — ~2–4 ms per text on CPU, ~46 MB RAM for the whole pipeline.
- **Multilingual** — 33 countries, 14 label languages, local address styles and phone formats.
- **Structure-agnostic** — free text, `key: value` forms, JSON, JSON-LD, or a mix of everything.
- **Multi-record** — several addresses / people / phones in one text → several records.

---

## 🎮 Playground (textarea + JS)

```bash
git clone https://github.com/worotyns/address.git && cd address
python -m venv .venv && . .venv/bin/activate
pip install -e .
python web/server.py              # → http://127.0.0.1:8000
```

Open **http://127.0.0.1:8000** and start typing or pasting.

| What | Details |
|---|---|
| Live check | **100 ms debounce** after the last keystroke; one request at a time; stale answers are dropped, the latest text is analyzed next |
| Shortcuts | `Ctrl/⌘ + Enter` runs immediately |
| Examples | PL footer · JSON-LD · US form · UA · two addresses · negative invoice |
| Results | record cards with labeled fields, raw JSON, copy-JSON button, counter + `ms`, light/dark theme |
| Frontend | one HTML file, zero JS dependencies; stdlib HTTP server on the backend |
| Flags | `--host` (default `127.0.0.1`), `--port` (default `8000`), `--model-dir` |
| Limits | 512 KB body, 50 000 chars per request |
| **Pure JS version** | **http://127.0.0.1:8000/web/pure.html** — 2.8 MB, offline, no Python/WASM/CDN (see below) |
| **WASM version** | **http://127.0.0.1:8000/wasm** — full Python pipeline via Pyodide (see below) |

**HTTP API** used by the page:

```bash
curl -s http://127.0.0.1:8000/api/health
# {"ok": true, "version": "0.1.0", "modelLoaded": true}

curl -s -X POST http://127.0.0.1:8000/api/extract \
  -H 'Content-Type: application/json' \
  -d '{"text":"Kontakt: Anna Nowak, ul. Lipowa 7, 05-500 Piaseczno, tel. 501 234 567"}'
# {"records":[{...}], "elapsedMs": 1.2, "chars": 67}
```

### ⚡ Browser-only: pure JS (no Python, no WASM)

The whole pipeline has a **zero-dependency JavaScript port** — tokenizer, hashed features, embeddings + MLP + CRF Viterbi, span assembly and normalization:

```bash
python web/server.py          # → http://127.0.0.1:8000/web/pure.html
# or any static server: python -m http.server 8000 → http://127.0.0.1:8000/web/pure.html
# or directly in Node:
node scripts/extract-js.mjs "Jan Kowalski, ul. Polna 5, 31-001 Kraków, tel. 601 234 567"
```

| | |
|---|---|
| Download | **~2.8 MB total** from your own server — no CDN, works offline |
| Files | `weights.bin` 2.5 MB · `lexicon.json` 174 KB · `model.json` 1 KB · JS ~48 KB · HTML 20 KB |
| Runtime | `web/js/{features,model,postprocess,index}.js` — plain ES modules, no dependencies |
| Speed | **~1–4 ms / text** in Node & browser (≈2.8 ms first render) |
| Parity with Python | tokenizer & BIO labels **100% identical** on all 1200 synthetic test examples; records identical (ignoring `phoneType`) on **1182 / 1200** synthetic and **30 / 30** handwritten examples |
| Phone note | JS uses a lightweight E.164 approximation instead of libphonenumber: `phoneType` is `null`, and a few exotic merged/invalid numbers normalize differently (the 18/1200 diffs) |

**npm tasks** (Node 20+, no `npm install` needed — zero packages):

| Command | What it does |
|---|---|
| `npm run generate-js` | Exports the Python-trained model + lexicons to `web/js/generated/` (`scripts/export_js.py`: float16 `weights.bin`, `model.json`, `lexicon.json`). Deterministic; run after retraining. Uses `$PYTHON`, `.venv/bin/python`, `python3` or `python`. |
| `npm run test-js` | Self-tests of the pure-JS runtime (5 scenarios + speed check, no Python needed) |
| `npm run extract-js -- "text…"` | CLI extraction in Node (prints records + ms) |
| `npm run serve` | Shortcut for `python web/server.py` |

The generated assets are committed, so the browser demo works straight from a clone. After retraining the model (`scripts/train_tiny.py`), refresh them with `npm run generate-js`.

### 🌐 Alternative: WASM (Pyodide)

If you want the **exact Python pipeline** (including `phonenumbers` metadata → `phoneType`) client-side with zero porting, there is also a WebAssembly demo: [Pyodide](https://pyodide.org/) runs CPython + NumPy + `phonenumbers` in the browser.

```bash
python web/server.py          # → http://127.0.0.1:8000/wasm
# or: python -m http.server 8000 → http://127.0.0.1:8000/web/wasm.html
```

- First load downloads **~12.7 MB**: Pyodide runtime 5.3 MB + NumPy 2.4 MB + `phonenumbers` 2.5 MB (from jsDelivr/PyPI CDN, internet needed once, then cached) + repo files 2.5 MB (model + package).
- No text ever leaves the browser; inference ~5–20 ms. Page source: `web/wasm.html`.

| Browser option | URL | First download | Offline | Speed | Notes |
|---|---|---|---|---|---|
| Server (Python + NumPy) | `/` | 2.5 MB model + server deps | ✅ | ~1–3 ms | reference implementation |
| **Pure JS** | `/web/pure.html` | **2.8 MB** | ✅ | ~1–4 ms | zero deps, parity 100% on labels; phones lack `phoneType` |
| WASM (Pyodide) | `/wasm` | 12.7 MB | after first load | 5–20 ms | exact Python pipeline, needs CDN on first visit |

---

## 🐍 Python API & CLI

```python
from address_extract import extract_records

extract_records("Jan Kowalski, ul. Polna 5 m. 2, 31-001 Kraków, tel. 601 234 567")
# [{'firstName': 'Jan', 'lastName': 'Kowalski',
#   'phoneNumber': '+48601234567', 'phoneNumbers': ['+48601234567'],
#   'phoneCountryCode': '+48', 'phoneType': 'mobile',
#   'street': 'Polna', 'house': '5', 'flat': '2',
#   'postCode': '31-001', 'zipCode': '31-001', 'city': 'Kraków',
#   'region': None, 'country': 'Poland', 'countryCode': 'PL'}]
```

```bash
echo "Jan Kowalski, ul. Polna 5, 31-001 Kraków, tel. 601 234 567" | address-extract --compact
# or: python -m address_extract --compact "..."
```

### Output fields

| Field | Example | Notes |
|---|---|---|
| `firstName`, `lastName` | `Jan`, `Kowalski` | any script; ALL-CAPS is title-cased |
| `phoneNumber` | `+48501234567` | E.164, validated by `phonenumbers` |
| `phoneNumbers` | `["+48221234567", "+48501234567"]` | all phones assigned to the record |
| `phoneCountryCode`, `phoneType` | `+48`, `mobile` | from libphonenumber metadata |
| `street` | `Marszałkowska` | generic prefix (`ul.`, `вул.`, …) stripped |
| `house`, `flat` | `12`, `3` | `12/3` → house 12 + flat 3 |
| `postCode`, `zipCode` | `00-001` | canonical per-country format; `zipCode` is an alias |
| `city` | `Warszawa` | |
| `region` | `mazowieckie`, `TX` | when present in text |
| `country`, `countryCode` | `Poland`, `PL` | English name + ISO-2, inferred when possible |

Missing fields are `null`; `phoneNumbers` is always a list.

---

## 🏗️ Architecture

```text
raw text
  │  regex tokenizer with char offsets (words, numbers, punctuation)
  ▼
feature extraction  —  hashed, deterministic, no vocabulary file
  │  • word identity (digits → 0, diacritics folded), char 2/3/4-grams
  │  • ±2 neighbour words & shapes, shape / length / flags, newline & gap flags
  │  • postcode formats (per country + GB/NL/CA/IE pairs), phone/house/date/url patterns
  │  • lexicons: cities, countries, regions, street words, first/last names,
  │    titles, company & unit words, field-label words in 14 languages
  │  • key:value lookback — "houseNumber": "63B", Kod pocztowy: 60-001 → field
  ▼
tiny CRF tagger  —  pure NumPy
  │  embeddings → ReLU MLP 60 → 128 → 23 → linear-chain CRF
  │  BIO labels: STREET · HOUSE · FLAT · CITY · REGION · POSTCODE ·
  │              COUNTRY · COUNTRY_CODE · PHONE · FIRST_NAME · LAST_NAME
  ▼
assembly & normalization  —  plain Python, no ML
  │  • spans → address clusters / person entities / phones → records
  │  • phones → libphonenumber (E.164 + type + calling code)
  │  • postcodes → canonical format + validation (33 countries)
  │  • country inference: city gazetteer / postcode / region / calling code
  │  • house+flat heuristics: "12/3", "Suite 200", "Unit 5, 12 High Street", "3ºB"
  ▼
list of records
```

### The model in numbers

| | |
|---|---|
| Parameters | **1.28 M** |
| Weights on disk | **2.3 MB** (`models/address-tiny/tiny.npz`, float16) + `meta.json` |
| Tables | word 24 000×24 · char 12 000×12 · ctx 40 000×12 · feat 6 000×12 |
| Head | MLP 60 → 128 → 23 + CRF 23×23 with BIO transition constraints |
| Inference deps | `numpy` + `phonenumbers` only |
| Load / speed / RAM | ~0.1 s · ~2–4 ms per text · ~46 MB peak RSS (CPU) |
| Windowing | none — the CRF runs over the full token sequence |

### Training data

`address_extract/data_generator.py` generates **12 000 synthetic examples** on demand (not shipped):

- **6 input modes:** free text with noise (NIP/REGON/IBAN/dates/prices), key-value forms, JSON-LD (schema.org), flat JSON, mixed, negatives.
- **Randomised layout:** shuffled fields, blocks, keys; 1–3 records per text; newlines or `,` / `•` / `|` / `;` separators.
- **33 countries & address styles:** PL/UA/DE/FR/ES/IT/NL/CZ/Nordic/US/GB/CA/AU…, 14 label languages.
- **Phones** from libphonenumber per-region examples in many formats; partial addresses; phone-only and name-only records.

---

## 📊 Quality

### Held-out synthetic test

1200 examples (seed 2028), never seen during training — `eval/test_report.txt`.

| Metric | Value |
|---|---|
| Entity span micro-F1 | **0.9890** (P 0.9886 / R 0.9893) |
| Single-record field P / R / F1 | 0.937 / 0.972 / **0.954** |
| All records field P / R / F1 | 0.904 / 0.950 / 0.927 |
| Full record exact — lenient* | **71.7%** |
| Full record exact — strict | 51.3% |
| `countryCode` recall when mentioned | 99.8% (914 / 916) |
| Phone-number list exact-match F1 | 0.765 |
| Negative texts with any false positive | 1 / 106 |

<details>
<summary><b>Per-type and per-field breakdown</b></summary>

**Span F1 by entity type**

| Type | F1 | Type | F1 |
|---|---|---|---|
| STREET | 0.993 | COUNTRY | 0.995 |
| HOUSE | 0.991 | COUNTRY_CODE | 0.987 |
| FLAT | 0.983 | PHONE | 0.978 |
| POSTCODE | 0.997 | FIRST_NAME | 0.991 |
| CITY | 0.987 | LAST_NAME | 0.990 |
| REGION | 0.978 | | |

**Span F1 by input mode:** form 0.984 · free 0.980 · json 0.993 · jsonld 0.996 · mixed 0.990

**Single-record field F1:** firstName 0.985 · lastName 0.985 · phoneNumber 0.935 · street 0.990 · house 0.976 · flat 0.962 · postCode 0.988 · city 0.980 · region 0.960 · countryCode 0.804*

</details>

\* `countryCode` precision is low only because the pipeline fills in an inferred country on records where the text did not state it; among records that mention it, precision is 1.000. The same effect, plus local-only phones without country context and phone ordering, explains why "all records" and exact-match scores are lower than span F1.

### Hand-written realistic set

`data/real/handwritten.jsonl` — 30 texts / 29 gold records (PL, EN, DE, FR, ES, IT, NL, CZ, UA footers, forms, JSON-LD, negatives), never trained on — `eval/real_report.txt`.

| Metric | Value |
|---|---|
| Records fully exact | **18 / 29** |
| Field micro P / R / F1 | 0.984 / 0.902 / **0.941** |
| Negative texts with false positive | 1 |

| Field | F1 | Field | F1 |
|---|---|---|---|
| street | 1.000 | flat | 0.947 |
| postCode | 0.980 | house | 0.923 |
| city | 0.962 | region | 0.857 |
| countryCode | 0.980 | firstName | 0.828 |
| phoneNumber | 0.939 | lastName | 0.815 |

### How it compares to a transformer

Same test sets, measured against a fine-tuned DistilBERT tagger from an earlier version of this project (since removed to keep the repo small):

| | **tiny** (shipped) | DistilBERT (reference) |
|---|---|---|
| Weights on disk | **2.3 MB** | 517 MB |
| Parameters | 1.28 M | 135 M |
| Process peak RSS | **46 MB** | 632 MB |
| Speed per text | **2–4 ms** | ~25 ms |
| Synthetic span F1 | 0.9890 | 0.9913 |
| Synthetic field F1 | 0.954 | 0.960 |
| Hand-written exact records | 18 / 29 | 28 / 29 |
| Hand-written field F1 | 0.941 | 0.998 |

**TL;DR** — near-parity on the synthetic distribution at **1/225 of the size, 1/13 of the RAM and ~10× the speed**; the transformer is clearly stronger on unseen hand-written text (names in unusual contexts, feminine surname forms, cities outside the gazetteer).

---

## 🛠️ Training from scratch

The trained weights are shipped, so training is optional. Requires `torch` (training only):

```bash
pip install -e ".[train]" pytest
```

**1. City gazetteer** — GeoNames `cities15000` → `address_extract/data/cities.json` (~150 KB):

```bash
mkdir -p data/raw
curl -L -o data/raw/cities15000.zip https://download.geonames.org/export/dump/cities15000.zip
unzip -o data/raw/cities15000.zip -d data/raw
python scripts/build_gazetteer.py
```

**2. Synthetic data** — 12 000 train / 1200 dev / 1200 test, deterministic per seed:

```bash
python scripts/generate_data.py --train 12000 --dev 1200 --test 1200
```

**3. Train** — ~19 s per epoch on 6 CPU threads, 16 epochs ≈ 5 min:

```bash
python scripts/train_tiny.py --epochs 16 --hidden 128 --lr 3e-3 --batch-size 64
# → models/address-tiny/{tiny.npz, meta.json, history.json}
```

**4. Refresh the pure-JS assets** after retraining:

```bash
npm run generate-js            # → web/js/generated/{weights.bin, model.json, lexicon.json}
npm run test-js                # self-tests, no Python needed
```

---

## 🧪 Evaluation & tests

```bash
python eval/evaluate_model.py --test data/synthetic/test.jsonl   # spans + fields → eval/test_report.txt
python eval/evaluate_real.py                                     # handwritten set → eval/real_report.txt
python -m pytest -q tests                                        # 46 tests, < 2 s
python scripts/demo.py                                           # sample extractions
npm run test-js                                                  # pure-JS runtime self-tests
```

Raw numbers: `eval/results.json`.

---

## 📁 Project layout

```text
address_extract/
  labels.py          entity types + 23 BIO labels
  tokenization.py    tokenizer with offsets, span→BIO, BIO→spans
  features.py        hashed token / context / lexicon / key:value features
  tiny.py            NumPy runtime: embeddings → MLP → CRF Viterbi
  countries.py       33 countries: aliases, calling codes, postcode formats, regions
  data/cities.json   city gazetteer — top-150 GeoNames cities per country (~150 KB)
  vocab.py           multilingual labels, names, streets, companies, noise templates
  data_generator.py  synthetic multilingual dataset generator
  normalize.py       phone / postcode / country / street / house-flat normalization
  assemble.py        spans → address clusters, persons, phones → records
  pipeline.py        extract_records(text) / extract(text) / load_model()
  utils.py           JSONL + span P/R/F1 helpers

models/address-tiny/ tiny.npz (2.3 MB) · meta.json · history.json
scripts/             build_gazetteer.py · generate_data.py · train_tiny.py · demo.py
                     export_js.py · generate-js.mjs · extract-js.mjs · test-js.mjs
eval/                evaluate_model.py · evaluate_real.py · reports
web/
  index.html         server-backed playground (textarea + JS, 100 ms debounce)
  pure.html          browser-only demo using the pure-JS runtime
  wasm.html          browser-only demo using Pyodide (WebAssembly)
  server.py          stdlib HTTP server (+ static routes for the demos)
  js/                pure-JS port of the pipeline:
    features.js        tokenizer + hashed features
    model.js           float16 weights → embeddings → MLP → CRF Viterbi
    postprocess.js     assembly + normalization (without libphonenumber)
    index.js           createExtractor() / loadExtractor()
    generated/         weights.bin (2.5 MB) · lexicon.json (174 KB) · model.json
package.json         npm scripts: generate-js · test-js · extract-js · serve (zero packages)
tests/               pytest suite
data/real/           handwritten realistic evaluation set
```

---

## ⚠️ Known limitations

- **Template-shaped training data** — rarer layouts (CJK multi-line addresses, "care of" chains, rural routes, building names without street numbers) are not covered.
- **Phone edge cases** — a local-format phone without any country clue stays as digits; several phones in one record may attach to the nearest address.
- **One small model** — weaker than a big transformer on unusual, unseen text (rare / feminine names, cities outside the top-150 gazetteer, quirky phrases); occasionally false-positives on subtle noise.
- **Scope** — company names are not extracted (only persons); emails and URLs are treated as noise.
- **Pure-JS phones** — the JS port has no libphonenumber: `phoneType` is `null` and a few exotic/invalid phone strings normalize differently (18 / 1200 synthetic records vs the Python backend); tokenization and BIO labels are identical.

---

<div align="center">

**[MIT License](LICENSE)** · made for people who like small models

</div>
