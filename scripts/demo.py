"""Show a few extractions on sample texts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from address_extract import extract_records  # noqa: E402

SAMPLES = [
    "Acme Sp. z o.o., ul. Marszałkowska 12/3, 00-001 Warszawa. Tel. +48 22 123 45 67",
    "Kontakt: Jan Kowalski | kom. 601 234 567 | 31-001 Kraków, ul. Polna 8 m. 5",
    '{"@context":"https://schema.org","@type":"Organization","name":"Muster GmbH",'
    '"address":{"@type":"PostalAddress","streetAddress":"Bahnhofstraße 12",'
    '"postalCode":"10115","addressLocality":"Berlin","addressCountry":"DE"},'
    '"telephone":"+49 30 1234567"}',
    "John Smith, 123 Main Street, Apt 4B, Springfield, IL 62704, (217) 555-0123",
    "ТОВ «Приклад», вул. Хрещатик 22, офіс 5, 01001 Київ, тел. +380 44 123 45 67",
    "Zamówienie nr 12345 z dnia 12.05.2024, NIP: 1234567890. Dziękujemy!",
]

if __name__ == "__main__":
    for text in SAMPLES:
        recs = extract_records(text)
        print("=" * 80)
        print(text)
        print(json.dumps(recs, ensure_ascii=False, indent=2))
