"""Build compact city gazetteer from GeoNames cities15000 + countryInfo."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "address_extract" / "data" / "cities.json"

TARGET = {
    "PL", "US", "GB", "DE", "FR", "ES", "IT", "NL", "CZ", "UA", "AT", "CH",
    "SE", "NO", "DK", "FI", "PT", "BR", "SK", "HU", "RO", "BE", "IE", "HR",
    "BG", "LT", "LV", "EE", "GR", "TR", "CA", "AU", "JP",
}

TOP_PER_COUNTRY = 150

# GeoNames sometimes returns English exonyms; prefer the local endonym for places
# well known to appear in local addresses.
OVERRIDES = {
    ("PL", "Warsaw"): "Warszawa",
    ("PL", "Cracow"): "Kraków",
    ("DE", "Munich"): "München",
    ("DE", "Cologne"): "Köln",
    ("DE", "Nuremberg"): "Nürnberg",
    ("DE", "Hanover"): "Hannover",
    ("FR", "Marseille"): "Marseille",
    ("IT", "Rome"): "Roma",
    ("IT", "Milan"): "Milano",
    ("IT", "Naples"): "Napoli",
    ("IT", "Turin"): "Torino",
    ("IT", "Florence"): "Firenze",
    ("IT", "Venice"): "Venezia",
    ("IT", "Genoa"): "Genova",
    ("IT", "Bologna"): "Bologna",
    ("ES", "Seville"): "Sevilla",
    ("ES", "Saragossa"): "Zaragoza",
    ("CZ", "Prague"): "Praha",
    ("CZ", "Pilsen"): "Plzeň",
    ("AT", "Vienna"): "Wien",
    ("CH", "Zurich"): "Zürich",
    ("CH", "Geneva"): "Genève",
    ("CH", "Basel"): "Basel",
    ("CH", "Lucerne"): "Luzern",
    ("NL", "The Hague"): "Den Haag",
    ("NL", "Rotterdam"): "Rotterdam",
    ("PT", "Lisbon"): "Lisboa",
    ("SE", "Gothenburg"): "Göteborg",
    ("DK", "Copenhagen"): "København",
    ("NO", "Oslo"): "Oslo",
    ("FI", "Helsinki"): "Helsinki",
    ("GR", "Athens"): "Αθήνα",
    ("GR", "Thessaloniki"): "Θεσσαλονίκη",
    ("TR", "Istanbul"): "İstanbul",
    ("UA", "Kyiv"): "Київ",
    ("UA", "Kharkiv"): "Харків",
    ("UA", "Lviv"): "Львів",
    ("UA", "Dnipro"): "Дніпро",
    ("UA", "Odesa"): "Одеса",
    ("UA", "Donetsk"): "Донецьк",
    ("UA", "Zaporizhzhya"): "Запоріжжя",
    ("UA", "Kryvyy Rih"): "Кривий Ріг",
    ("SK", "Bratislava"): "Bratislava",
    ("HU", "Budapest"): "Budapest",
    ("RO", "Bucharest"): "București",
    ("BE", "Brussels"): "Bruxelles",
    ("BE", "Antwerp"): "Antwerpen",
    ("BE", "Ghent"): "Gent",
    ("BE", "Bruges"): "Brugge",
    ("BE", "Liège"): "Liège",
    ("HR", "Zagreb"): "Zagreb",
    ("BG", "Sofia"): "София",
    ("BG", "Plovdiv"): "Пловдив",
    ("BG", "Varna"): "Варна",
    ("LT", "Vilnius"): "Vilnius",
    ("LV", "Riga"): "Rīga",
    ("EE", "Tallinn"): "Tallinn",
    ("JP", "Tokyo"): "Tokyo",
    ("JP", "Osaka"): "Osaka",
    ("CA", "Montreal"): "Montréal",
    ("CA", "Quebec"): "Québec",
    ("AU", "Sydney"): "Sydney",
    ("US", "New York City"): "New York",
}


def main() -> None:
    per_country: dict[str, list[tuple[int, str, str]]] = {}
    with open(RAW / "cities15000.txt", encoding="utf-8") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            cc = p[8]
            if cc not in TARGET:
                continue
            name = p[1]
            asciiname = p[2]
            population = int(p[14] or 0)
            per_country.setdefault(cc, []).append((population, name, asciiname))

    out: dict[str, list[dict]] = {}
    for cc, rows in sorted(per_country.items()):
        rows.sort(reverse=True)
        out[cc] = [
            {
                "name": OVERRIDES.get((cc, name), name),
                "ascii": asciiname,
            }
            for _, name, asciiname in rows[:TOP_PER_COUNTRY]
        ]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    total = sum(len(v) for v in out.values())
    print(f"Wrote {OUT} with {total} cities across {len(out)} countries ({OUT.stat().st_size/1024:.0f} KB)")


if __name__ == "__main__":
    main()
