# address-extract

**2.3 MB multilingual model that pulls names, phone numbers and structured postal addresses out of arbitrary text** — free text, footers, form dumps, JSON, JSON-LD. No LLM, no PyTorch at inference, ~2–4 ms per text on CPU.

Inspired by [webxtract](https://github.com/taehnkim/webxtract), built for a harder job: input is just a **string**, not HTML.

```
Acme Sp. z o.o.
ul. Marszałkowska 12/3
00-001 Warszawa
tel. +48 22 123 45 67, kom. 601 234 567
```
→
```json
[{
  "firstName": null, "lastName": null,
  "phoneNumber": "+48221234567",
  "phoneNumbers": ["+48221234567", "+48601234567"],
  "phoneCountryCode": "+48", "phoneType": "landline",
  "street": "Marszałkowska", "house": "12", "flat": "3",
  "postCode": "00-001", "zipCode": "00-001",
  "city": "Warszawa", "region": null,
  "country": "Poland", "countryCode": "PL"
}]
```

## Playground (textarea + JS)

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e .
python web/server.py                       # → http://127.0.0.1:8000
```

Open **http://127.0.0.1:8000** and type/paste text. The page:

- sends text to the local model after a **100 ms debounce**, one request at a time (stale answers are dropped, latest text is analyzed next);
- `Ctrl/⌘ + Enter` runs immediately; example chips: PL footer, JSON-LD, US form, UA, two addresses, negative invoice;
- shows record cards with labeled fields, raw JSON view, copy-JSON button, counter and `ms`, light/dark theme;
- has zero front-end dependencies (one HTML file, stdlib HTTP server).

HTTP API (used by the page):

```bash
curl -s http://127.0.0.1:8000/api/health
# {"ok": true, "version": "0.1.0", "modelLoaded": true}

curl -s -X POST http://127.0.0.1:8000/api/extract \
  -H 'Content-Type: application/json' \
  -d '{"text":"Kontakt: Anna Nowak, ul. Lipowa 7, 05-500 Piaseczno, tel. 501 234 567"}'
# {"records":[{...}], "elapsedMs": 1.2, "chars": 67}
```

`web/server.py` flags: `--host` (default `127.0.0.1`), `--port` (default `8000`), `--model-dir`. Limits: 512 KB body, 50 000 chars.

## Python API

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

CLI:

```bash
echo "Jan Kowalski, ul. Polna 5, 31-001 Kraków, tel. 601 234 567" | address-extract --compact
# or: python -m address_extract --compact "..."
```

**Fields** (`null` when missing): `firstName`, `lastName`, `phoneNumber` (E.164), `phoneNumbers`, `phoneCountryCode`, `phoneType`, `street` (prefix like `ul.` / `вул.` stripped), `house`, `flat`, `postCode`, `zipCode` (alias), `city`, `region`, `country` (English name), `countryCode` (ISO-2). Input with several addresses/people returns several records.

## Architecture

```
raw text
  │  regex tokenizer with char offsets (words, numbers, punctuation)
  ▼
feature extraction (hashed, deterministic, no vocabulary file)
  │  word identity (digit-normalised, diacritics folded), char 2/3/4-grams,
  │  ±2 neighbour words & shapes, shape/length/flags, newline/gap flags,
  │  postcode formats (per country + GB/NL/CA/IE pairs), phone/house/date/url patterns,
  │  lexicons: cities (GeoNames), countries, regions, street words, first/last names,
  │  titles, company/unit words, field-label words in 14 languages,
  │  key:value lookback ("houseNumber": "63B", Kod pocztowy: 60-001, Imię: Jan → field)
  ▼
tiny CRF tagger (pure NumPy): embeddings → ReLU MLP 60→128→23 → linear-chain CRF
  │  BIO labels: STREET, HOUSE, FLAT, CITY, REGION, POSTCODE, COUNTRY, COUNTRY_CODE,
  │              PHONE, FIRST_NAME, LAST_NAME  (+ O)
  ▼
assembly & normalization (plain Python, no ML)
  │  spans → address clusters / person entities / phones → records
  │  phones: libphonenumber → E.164 + type + calling code
  │  postcodes: canonical format per country (33 countries), validation
  │  country inference: city gazetteer / postcode / region / calling code
  │  house+flat heuristics: "12/3", "Suite 200", "Unit 5, 12 High Street", "3ºB"
  ▼
list of records
```

**Model size:** 1.28 M parameters, float16 on disk (`models/address-tiny/tiny.npz`, 2.3 MB) + `meta.json`.
Tables: word 24 000×24, char 12 000×12, ctx 40 000×12, feat 6 000×12, MLP 60→128→23, CRF 23×23 with BIO transition constraints.
**Dependencies at inference:** `numpy` + `phonenumbers` only. Full-pipeline process peak RSS ≈ **46 MB**, model load ≈ **0.1 s**, throughput ≈ **2–4 ms/text** (CPU). There is no windowing — the CRF runs over the whole token sequence.

**Data generation** (`address_extract/data_generator.py`, used for training only): 12 000 synthetic examples across 6 modes — free text with noise (NIP/REGON/IBAN/dates/prices), key-value forms, JSON-LD (schema.org), flat JSON, mixed, negatives — with shuffled field/block/key order, 33 countries and address styles (PL/UA/DE/FR/ES/IT/NL/CZ/Nordic/US/GB/CA/AU…), 14 label languages, phone numbers from libphonenumber examples in many formats, partial addresses, 1–3 records per text. Dataset is generated on demand, not shipped.

## Quality

**Held-out synthetic test** (1200 examples, seed 2028 — never used in training):

| metric | value |
|---|---|
| Entity span micro-F1 (exact span + type) | **0.9890** (P 0.9886 / R 0.9893) |
| per type F1: STREET / HOUSE / FLAT / POSTCODE / CITY / REGION | 0.993 / 0.991 / 0.983 / 0.997 / 0.987 / 0.978 |
| per type F1: PHONE / FIRST_NAME / LAST_NAME / COUNTRY / COUNTRY_CODE | 0.978 / 0.991 / 0.990 / 0.995 / 0.987 |
| per mode F1: form / free / json / jsonld / mixed | 0.984 / 0.980 / 0.993 / 0.996 / 0.990 |
| Single-record examples — field P / R / F1 (micro) | 0.937 / 0.972 / **0.954** |
| All records (incl. multi-record) — field P / R / F1 | 0.904 / 0.950 / 0.927 |
| Full record exact match (lenient: ignores extra inferred `countryCode`) | **71.7%** |
| `countryCode` recall when mentioned in text | 99.8% (914/916) |
| Phone-number list exact match F1 | 0.765 |
| Negative texts with any false positive | 1 / 106 |

Per-field F1 (single-record): firstName 0.985, lastName 0.985, phoneNumber 0.935, street 0.990, house 0.976, flat 0.962, postCode 0.988, city 0.980, region 0.960, countryCode 0.804*.

*\*`countryCode` precision is low only because the pipeline fills in an inferred country on records where the text did not state it; precision among records that mention it is 1.000. The same effect, plus local-only phone numbers without country context and phone ordering, explains why "all records" F1 and exact-match are lower than span F1.*

**Hand-written realistic set** (`data/real/handwritten.jsonl`: 30 texts, 29 gold records — PL/EN/DE/FR/ES/IT/NL/CZ/UA footers, forms, JSON-LD, negatives; never trained on):

| metric | value |
|---|---|
| Records fully exact | **18 / 29** |
| Field micro P / R / F1 | 0.984 / 0.902 / **0.941** |
| per field F1: street / postCode / city / countryCode | 1.000 / 0.980 / 0.962 / 0.980 |
| per field F1: phoneNumber / flat / house / region | 0.939 / 0.947 / 0.923 / 0.857 |
| per field F1: firstName / lastName | 0.828 / 0.815 |
| Negative texts with false positive | 1 |

**Reference:** an earlier version of this project used a fine-tuned DistilBERT (`distilbert-base-multilingual-cased`, 135 M params, 517 MB) as the tagger. Same test set: span F1 0.9913, single-record field F1 0.960, lenient exact 74.1%, handwritten set 28/29 and field F1 0.998 — at 517 MB on disk, ~632 MB RAM, ~25 ms/text. The tiny CRF reaches near-parity on the synthetic distribution at **1/225 of the size, 1/13 of the RAM and ~10× the speed**; the transformer remains clearly stronger on unseen hand-written text (names in unusual contexts, feminine surname forms, cities outside the gazetteer). It was removed from the repo to keep it small.

## Training

Requires `torch` (training only) and test data generated locally:

```bash
pip install -e ".[train]" pytest

# 1. city gazetteer (GeoNames cities15000, ~150 KB output)
mkdir -p data/raw && curl -L -o data/raw/cities15000.zip https://download.geonames.org/export/dump/cities15000.zip
unzip -o data/raw/cities15000.zip -d data/raw
python scripts/build_gazetteer.py

# 2. synthetic data
python scripts/generate_data.py --train 12000 --dev 1200 --test 1200

# 3. train tiny tagger (~19 s/epoch on 6 CPU threads; 16 epochs ≈ 5 min)
python scripts/train_tiny.py --epochs 16 --hidden 128 --lr 3e-3 --batch-size 64
# → saves best model to models/address-tiny/{tiny.npz,meta.json,history.json}
```

## Evaluation

```bash
python eval/evaluate_model.py --test data/synthetic/test.jsonl   # spans + field metrics → eval/test_report.txt
python eval/evaluate_real.py                                     # hand-written set → eval/real_report.txt
python -m pytest -q tests
python scripts/demo.py
```

Reports live in `eval/`; raw numbers in `eval/results.json`.

## Project layout

```
address_extract/
  labels.py          entity types + BIO labels (23)
  tokenization.py    tokenizer with offsets, span→BIO, BIO→spans
  features.py        hashed token/context/lexicon/key:value features
  tiny.py            NumPy runtime: embeddings → MLP → CRF Viterbi
  countries.py       33 countries: aliases, calling codes, postcode formats, regions
  data/cities.json   city gazetteer (top-150 GeoNames cities per country, ~150 KB)
  vocab.py           multilingual labels, names, streets, companies, noise templates
  data_generator.py  synthetic multilingual dataset generator
  normalize.py       phone/postcode/country/street/house-flat normalization + inference
  assemble.py        spans → address clusters / persons / phones → records
  pipeline.py        extract_records(text) / extract(text) / load_model()
  utils.py           JSONL + span P/R/F1 helpers
models/address-tiny/ tiny.npz (2.3 MB) + meta.json + history.json
scripts/             build_gazetteer.py, generate_data.py, train_tiny.py, demo.py
eval/                evaluate_model.py, evaluate_real.py, reports
web/                 index.html (textarea + JS playground), server.py (stdlib HTTP server)
tests/               pytest suite (model, features, normalization, assembly, generator)
data/real/           handwritten realistic evaluation set
```

## Known limitations

- Template-shaped synthetic training data: rarer layouts (CJK multi-line addresses, "care of" chains, rural routes, building names without street numbers) are not covered.
- Local-format phone without any country clue stays as digits; several phones in one record may be attached to the nearest address.
- One small model only: it is weaker than a big transformer on unusual, unseen text (rare/feminine names, cities outside the top-150 gazetteer, quirky phrases) and occasionally produces a false positive on subtle noise.
- Company names are not extracted (only persons); emails/URLs are treated as noise.
- `python` used above means the `.venv` interpreter after activation.

## License

MIT
