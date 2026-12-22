"""Country metadata: names/aliases, calling codes, postal formats, regions."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

# Address style controls how synthetic addresses are rendered:
#   pl / fr / es / it / pt / ua / cz  -> (optional) prefix + street name, house after street
#   de / nl / hu / nordic             -> compound street name, house after street
#   us                                -> house number + street name + suffix, state + ZIP after city
COUNTRIES: dict[str, dict[str, Any]] = {
    "PL": {
        "name": "Poland",
        "iso3": "POL",
        "calling": "48",
        "lang": "pl",
        "style": "pl",
        "post_before_city": True,
        "house_after_street": True,
        "aliases": [
            "Polska", "Poland", "Rzeczpospolita Polska", "RP", "PL", "POL",
            "Polen", "Pologne", "Polonia",
        ],
        "regions": [
            "mazowieckie", "małopolskie", "śląskie", "wielkopolskie", "dolnośląskie",
            "pomorskie", "zachodniopomorskie", "kujawsko-pomorskie", "lubelskie",
            "podkarpackie", "łódzkie", "warmińsko-mazurskie", "świętokrzyskie",
            "podlaskie", "lubuskie", "opolskie",
        ],
    },
    "US": {
        "name": "United States",
        "iso3": "USA",
        "calling": "1",
        "lang": "en",
        "style": "us",
        "post_before_city": False,
        "house_after_street": False,
        "aliases": [
            "United States", "United States of America", "USA", "US", "U.S.A.", "U.S.",
            "Stany Zjednoczone", "Stany Zjednoczone Ameryki", "Ameryka", "Stany", "Etats-Unis",
            "Vereinigte Staaten", "Estados Unidos",
        ],
        "regions": [
            "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "FL", "GA", "HI", "ID",
            "IL", "IN", "IA", "KS", "KY", "LA", "ME", "MD", "MA", "MI", "MN", "MS",
            "MO", "MT", "NE", "NV", "NH", "NJ", "NM", "NY", "NC", "ND", "OH", "OK",
            "OR", "PA", "RI", "SC", "SD", "TN", "TX", "UT", "VT", "VA", "WA", "WV",
            "WI", "WY", "DC",
        ],
    },
    "GB": {
        "name": "United Kingdom",
        "iso3": "GBR",
        "calling": "44",
        "lang": "en",
        "style": "us",
        "post_before_city": False,
        "house_after_street": False,
        "aliases": [
            "United Kingdom", "UK", "U.K.", "Great Britain", "Wielka Brytania",
            "England", "Anglia", "Scotland", "Szkocja", "Wales", "Walia",
            "Northern Ireland", "Irlandia Północna", "GBR", "GB",
        ],
        "regions": [
            "Greater London", "Greater Manchester", "West Midlands", "West Yorkshire",
            "Merseyside", "South Yorkshire", "Tyne and Wear", "Kent", "Essex",
            "Hampshire", "Surrey", "Lancashire", "Hertfordshire", "Norfolk", "Suffolk",
            "Scotland", "Wales", "Northern Ireland",
        ],
    },
    "DE": {
        "name": "Germany",
        "iso3": "DEU",
        "calling": "49",
        "lang": "de",
        "style": "de",
        "post_before_city": True,
        "house_after_street": True,
        "aliases": [
            "Germany", "Deutschland", "Niemcy", "Federal Republic of Germany",
            "Allemagne", "Alemania", "Germania", "DE", "DEU",
        ],
        "regions": [
            "Baden-Württemberg", "Bayern", "Berlin", "Brandenburg", "Bremen",
            "Hamburg", "Hessen", "Mecklenburg-Vorpommern", "Niedersachsen",
            "Nordrhein-Westfalen", "Rheinland-Pfalz", "Saarland", "Sachsen",
            "Sachsen-Anhalt", "Schleswig-Holstein", "Thüringen",
            "BW", "BY", "BE", "BB", "HB", "HH", "HE", "MV", "NI", "NW", "RP", "SL", "SN", "ST", "SH", "TH",
        ],
    },
    "FR": {
        "name": "France",
        "iso3": "FRA",
        "calling": "33",
        "lang": "fr",
        "style": "fr",
        "post_before_city": True,
        "house_after_street": True,
        "aliases": [
            "France", "Francja", "République française", "Republique francaise",
            "Frankreich", "Francia", "FR", "FRA",
        ],
        "regions": [
            "Île-de-France", "Auvergne-Rhône-Alpes", "Bourgogne-Franche-Comté",
            "Bretagne", "Centre-Val de Loire", "Corse", "Grand Est", "Hauts-de-France",
            "Normandie", "Nouvelle-Aquitaine", "Occitanie", "Pays de la Loire",
            "Provence-Alpes-Côte d'Azur",
        ],
    },
    "ES": {
        "name": "Spain",
        "iso3": "ESP",
        "calling": "34",
        "lang": "es",
        "style": "es",
        "post_before_city": True,
        "house_after_street": True,
        "aliases": [
            "Spain", "España", "Espana", "Hiszpania", "Kingdom of Spain",
            "Espagne", "Spanien", "Spagna", "ES", "ESP",
        ],
        "regions": [
            "Andalucía", "Aragón", "Asturias", "Baleares", "Canarias", "Cantabria",
            "Castilla-La Mancha", "Castilla y León", "Cataluña", "Catalunya",
            "Comunidad Valenciana", "Extremadura", "Galicia", "La Rioja", "Madrid",
            "Murcia", "Navarra", "País Vasco", "Euskadi",
        ],
    },
    "IT": {
        "name": "Italy",
        "iso3": "ITA",
        "calling": "39",
        "lang": "it",
        "style": "it",
        "post_before_city": True,
        "house_after_street": True,
        "aliases": [
            "Italy", "Italia", "Włochy", "Wlochy", "Repubblica Italiana",
            "Italie", "Italien", "IT", "ITA",
        ],
        "regions": [
            "Lombardia", "Lazio", "Campania", "Sicilia", "Veneto", "Emilia-Romagna",
            "Piemonte", "Puglia", "Toscana", "Calabria", "Sardegna", "Liguria",
            "Marche", "Abruzzo", "Friuli-Venezia Giulia", "Trentino-Alto Adige",
            "Umbria", "Basilicata", "Molise", "Valle d'Aosta",
        ],
    },
    "NL": {
        "name": "Netherlands",
        "iso3": "NLD",
        "calling": "31",
        "lang": "nl",
        "style": "nl",
        "post_before_city": True,
        "house_after_street": True,
        "aliases": [
            "Netherlands", "Nederland", "Holandia", "The Netherlands", "Holland",
            "Niederlande", "Pays-Bas", "Países Bajos", "NL", "NLD",
        ],
        "regions": [
            "Noord-Holland", "Zuid-Holland", "Utrecht", "Noord-Brabant", "Gelderland",
            "Overijssel", "Friesland", "Groningen", "Drenthe", "Flevoland",
            "Zeeland", "Limburg",
        ],
    },
    "CZ": {
        "name": "Czechia",
        "iso3": "CZE",
        "calling": "420",
        "lang": "cs",
        "style": "cz",
        "post_before_city": True,
        "house_after_street": True,
        "aliases": [
            "Czechia", "Czech Republic", "Česko", "Cesko", "Česká republika",
            "Ceska republika", "Czechy", "Tschechien", "Tchéquie", "CZ", "CZE",
        ],
        "regions": [
            "Hlavní město Praha", "Středočeský kraj", "Jihočeský kraj", "Plzeňský kraj",
            "Karlovarský kraj", "Ústecký kraj", "Liberecký kraj", "Královéhradecký kraj",
            "Pardubický kraj", "Kraj Vysočina", "Jihomoravský kraj", "Olomoucký kraj",
            "Zlínský kraj", "Moravskoslezský kraj",
        ],
    },
    "UA": {
        "name": "Ukraine",
        "iso3": "UKR",
        "calling": "380",
        "lang": "uk",
        "style": "ua",
        "post_before_city": True,
        "house_after_street": True,
        "aliases": [
            "Ukraine", "Україна", "Украина", "Ukraina", "Ukrayina",
            "Украина", "UA", "UKR",
        ],
        "regions": [
            "Київська область", "Львівська область", "Одеська область",
            "Харківська область", "Дніпропетровська область", "Запорізька область",
            "Вінницька область", "Полтавська область", "Київ", "Львів",
        ],
    },
    "AT": {
        "name": "Austria", "iso3": "AUT", "calling": "43", "lang": "de", "style": "de",
        "post_before_city": True, "house_after_street": True,
        "aliases": ["Austria", "Österreich", "Osterreich", "Austria", "AT", "AUT"],
        "regions": ["Wien", "Niederösterreich", "Oberösterreich", "Steiermark", "Tirol",
                    "Kärnten", "Salzburg", "Vorarlberg", "Burgenland"],
    },
    "CH": {
        "name": "Switzerland", "iso3": "CHE", "calling": "41", "lang": "de", "style": "de",
        "post_before_city": True, "house_after_street": True,
        "aliases": ["Switzerland", "Schweiz", "Suisse", "Svizzera", "Szwajcaria",
                    "CH", "CHE"],
        "regions": ["Zürich", "Bern", "Luzern", "Basel-Stadt", "Genève", "Vaud",
                    "Ticino", "Aargau", "St. Gallen", "Zug"],
    },
    "SE": {
        "name": "Sweden", "iso3": "SWE", "calling": "46", "lang": "sv", "style": "de",
        "post_before_city": True, "house_after_street": True,
        "aliases": ["Sweden", "Sverige", "Szwecja", "SE", "SWE"],
        "regions": ["Stockholm", "Västra Götaland", "Skåne", "Uppsala", "Östergötland",
                    "Jönköping", "Halland", "Örebro"],
    },
    "NO": {
        "name": "Norway", "iso3": "NOR", "calling": "47", "lang": "no", "style": "de",
        "post_before_city": True, "house_after_street": True,
        "aliases": ["Norway", "Norge", "Norwegia", "NO", "NOR"],
        "regions": ["Oslo", "Viken", "Innlandet", "Vestland", "Rogaland", "Trøndelag",
                    "Nordland", "Troms"],
    },
    "DK": {
        "name": "Denmark", "iso3": "DNK", "calling": "45", "lang": "da", "style": "de",
        "post_before_city": True, "house_after_street": True,
        "aliases": ["Denmark", "Danmark", "Dania", "DK", "DNK"],
        "regions": ["Hovedstaden", "Sjælland", "Syddanmark", "Midtjylland", "Nordjylland"],
    },
    "FI": {
        "name": "Finland", "iso3": "FIN", "calling": "358", "lang": "fi", "style": "de",
        "post_before_city": True, "house_after_street": True,
        "aliases": ["Finland", "Suomi", "Finlandia", "FI", "FIN"],
        "regions": ["Uusimaa", "Pirkanmaa", "Varsinais-Suomi", "Pohjois-Pohjanmaa",
                    "Keski-Suomi", "Lappi"],
    },
    "PT": {
        "name": "Portugal", "iso3": "PRT", "calling": "351", "lang": "pt", "style": "pt",
        "post_before_city": True, "house_after_street": True,
        "aliases": ["Portugal", "Portugalia", "PT", "PRT"],
        "regions": ["Lisboa", "Porto", "Braga", "Coimbra", "Faro", "Aveiro",
                    "Setúbal", "Madeira"],
    },
    "BR": {
        "name": "Brazil", "iso3": "BRA", "calling": "55", "lang": "pt", "style": "pt",
        "post_before_city": False, "house_after_street": True,
        "aliases": ["Brazil", "Brasil", "Brazylia", "BR", "BRA"],
        "regions": ["SP", "RJ", "MG", "RS", "PR", "BA", "SC", "PE", "CE", "DF",
                    "São Paulo", "Rio de Janeiro", "Minas Gerais"],
    },
    "SK": {
        "name": "Slovakia", "iso3": "SVK", "calling": "421", "lang": "sk", "style": "cz",
        "post_before_city": True, "house_after_street": True,
        "aliases": ["Slovakia", "Slovensko", "Słowacja", "Slowacja", "SK", "SVK"],
        "regions": ["Bratislavský kraj", "Košický kraj", "Žilinský kraj",
                    "Banskobystrický kraj", "Prešovský kraj", "Nitriansky kraj",
                    "Trnavský kraj", "Trenčiansky kraj"],
    },
    "HU": {
        "name": "Hungary", "iso3": "HUN", "calling": "36", "lang": "hu", "style": "hu",
        "post_before_city": True, "house_after_street": True,
        "aliases": ["Hungary", "Magyarország", "Magyarorszag", "Węgry", "Wegry",
                    "HU", "HUN"],
        "regions": ["Budapest", "Pest", "Győr-Moson-Sopron", "Hajdú-Bihar",
                    "Szabolcs-Szatmár-Bereg", "Borsod-Abaúj-Zemplén", "Csongrád-Csanád"],
    },
    "RO": {
        "name": "Romania", "iso3": "ROU", "calling": "40", "lang": "ro", "style": "fr",
        "post_before_city": True, "house_after_street": True,
        "aliases": ["Romania", "România", "Romania", "Rumunia", "RO", "ROU"],
        "regions": ["București", "Cluj", "Timiș", "Iași", "Constanța", "Brașov",
                    "Prahova", "Dolj"],
    },
    "BE": {
        "name": "Belgium", "iso3": "BEL", "calling": "32", "lang": "nl", "style": "nl",
        "post_before_city": True, "house_after_street": True,
        "aliases": ["Belgium", "België", "Belgie", "Belgique", "Belgien", "Belgia",
                    "BE", "BEL"],
        "regions": ["Antwerpen", "Oost-Vlaanderen", "West-Vlaanderen", "Limburg",
                    "Vlaams-Brabant", "Hainaut", "Liège", "Bruxelles-Capitale"],
    },
    "IE": {
        "name": "Ireland", "iso3": "IRL", "calling": "353", "lang": "en", "style": "us",
        "post_before_city": False, "house_after_street": False,
        "aliases": ["Ireland", "Éire", "Eire", "Irlandia", "Republic of Ireland",
                    "IE", "IRL"],
        "regions": ["Dublin", "Cork", "Galway", "Limerick", "Waterford", "Kerry",
                    "Mayo", "Donegal"],
    },
    "HR": {
        "name": "Croatia", "iso3": "HRV", "calling": "385", "lang": "hr", "style": "de",
        "post_before_city": True, "house_after_street": True,
        "aliases": ["Croatia", "Hrvatska", "Chorwacja", "HR", "HRV"],
        "regions": ["Zagreb", "Split-Dalmatia", "Primorje-Gorski Kotar", "Osijek-Baranja",
                    "Zadar", "Istria", "Dubrovnik-Neretva"],
    },
    "BG": {
        "name": "Bulgaria", "iso3": "BGR", "calling": "359", "lang": "bg", "style": "fr",
        "post_before_city": True, "house_after_street": True,
        "aliases": ["Bulgaria", "България", "Bułgaria", "BG", "BGR"],
        "regions": ["Sofia", "Plovdiv", "Varna", "Burgas", "Ruse", "Stara Zagora"],
    },
    "LT": {
        "name": "Lithuania", "iso3": "LTU", "calling": "370", "lang": "lt", "style": "de",
        "post_before_city": True, "house_after_street": True,
        "aliases": ["Lithuania", "Lietuva", "Litwa", "LT", "LTU"],
        "regions": ["Vilniaus apskritis", "Kauno apskritis", "Klaipėdos apskritis",
                    "Šiaulių apskritis", "Panevėžio apskritis"],
    },
    "LV": {
        "name": "Latvia", "iso3": "LVA", "calling": "371", "lang": "lv", "style": "de",
        "post_before_city": True, "house_after_street": True,
        "aliases": ["Latvia", "Latvija", "Łotwa", "Lotwa", "LV", "LVA"],
        "regions": ["Rīga", "Vidzeme", "Kurzeme", "Zemgale", "Latgale"],
    },
    "EE": {
        "name": "Estonia", "iso3": "EST", "calling": "372", "lang": "et", "style": "de",
        "post_before_city": True, "house_after_street": True,
        "aliases": ["Estonia", "Eesti", "Estonia", "EE", "EST"],
        "regions": ["Harjumaa", "Tartumaa", "Pärnumaa", "Ida-Virumaa", "Lääne-Virumaa"],
    },
    "GR": {
        "name": "Greece", "iso3": "GRC", "calling": "30", "lang": "el", "style": "de",
        "post_before_city": True, "house_after_street": True,
        "aliases": ["Greece", "Ελλάδα", "Ellada", "Grecja", "GR", "GRC"],
        "regions": ["Αττική", "Κεντρική Μακεδονία", "Θεσσαλία", "Κρήτη", "Ήπειρος"],
    },
    "TR": {
        "name": "Turkey", "iso3": "TUR", "calling": "90", "lang": "tr", "style": "fr",
        "post_before_city": True, "house_after_street": True,
        "aliases": ["Turkey", "Türkiye", "Turkiye", "Turcja", "TR", "TUR"],
        "regions": ["İstanbul", "Ankara", "İzmir", "Bursa", "Antalya", "Konya"],
    },
    "CA": {
        "name": "Canada", "iso3": "CAN", "calling": "1", "lang": "en", "style": "us",
        "post_before_city": False, "house_after_street": False,
        "aliases": ["Canada", "Kanada", "CA", "CAN"],
        "regions": ["ON", "QC", "BC", "AB", "MB", "SK", "NS", "NB", "NL", "PE",
                    "Ontario", "Quebec", "British Columbia", "Alberta"],
    },
    "AU": {
        "name": "Australia", "iso3": "AUS", "calling": "61", "lang": "en", "style": "us",
        "post_before_city": False, "house_after_street": False,
        "aliases": ["Australia", "Australien", "AU", "AUS"],
        "regions": ["NSW", "VIC", "QLD", "WA", "SA", "TAS", "ACT", "NT",
                    "New South Wales", "Victoria", "Queensland", "Western Australia"],
    },
}


def _norm_alias(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.lower().replace(".", "").replace("-", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


ALIAS_TO_ISO: dict[str, str] = {}
for _iso, _meta in COUNTRIES.items():
    for _alias in [_iso, _meta["iso3"], _meta["name"], *_meta["aliases"]]:
        ALIAS_TO_ISO[_norm_alias(_alias)] = _iso
        # also add unaccented/ascii variant
for _iso, _meta in COUNTRIES.items():
    ALIAS_TO_ISO.setdefault(_iso.lower(), _iso)

ISO3_TO_ISO2 = {m["iso3"]: iso for iso, m in COUNTRIES.items()}
CALLING_TO_ISO: dict[str, list[str]] = {}
for _iso, _meta in COUNTRIES.items():
    CALLING_TO_ISO.setdefault(_meta["calling"], []).append(_iso)


def resolve_country(raw: str | None) -> str | None:
    """Resolve a country mention (name / ISO2 / ISO3 / alias) to ISO2."""
    if not raw:
        return None
    key = _norm_alias(raw)
    if key in ALIAS_TO_ISO:
        return ALIAS_TO_ISO[key]
    up = raw.strip().upper()
    if up in COUNTRIES:
        return up
    if up in ISO3_TO_ISO2:
        return ISO3_TO_ISO2[up]
    # try longest alias contained? handled by caller when needed
    return None


# ---------------------------------------------------------------------------
# Postal codes
# ---------------------------------------------------------------------------

POSTCODE_FORMATS = {
    "PL": ("NN-NNN", r"^\d{2}-\d{3}$"),
    "US": ("NNNNN or NNNNN-NNNN", r"^\d{5}(?:-\d{4})?$"),
    "GB": ("A9 9AA / AA99 9AA etc.", r"^[A-Z]{1,2}\d[A-Z\d]?\s?\d[A-Z]{2}$"),
    "DE": ("NNNNN", r"^\d{5}$"),
    "FR": ("NNNNN", r"^\d{5}$"),
    "ES": ("NNNNN", r"^\d{5}$"),
    "IT": ("NNNNN", r"^\d{5}$"),
    "NL": ("NNNN AA", r"^\d{4}\s?[A-Z]{2}$"),
    "CZ": ("NNN NN", r"^\d{3}\s?\d{2}$"),
    "SK": ("NNN NN", r"^\d{3}\s?\d{2}$"),
    "UA": ("NNNNN", r"^\d{5}$"),
    "AT": ("NNNN", r"^\d{4}$"),
    "CH": ("NNNN", r"^\d{4}$"),
    "BE": ("NNNN", r"^\d{4}$"),
    "SE": ("NNN NN", r"^\d{3}\s?\d{2}$"),
    "NO": ("NNNN", r"^\d{4}$"),
    "DK": ("NNNN", r"^\d{4}$"),
    "FI": ("NNNNN", r"^\d{5}$"),
    "PT": ("NNNN-NNN", r"^\d{4}-\d{3}$"),
    "BR": ("NNNNN-NNN", r"^\d{5}-\d{3}$"),
    "HU": ("NNNN", r"^\d{4}$"),
    "RO": ("NNNNNN", r"^\d{6}$"),
    "IE": ("A99 A999", r"^[A-Z]\d{2}\s?[A-Z0-9]{4}$"),
    "HR": ("NNNNN", r"^\d{5}$"),
    "BG": ("NNNN", r"^\d{4}$"),
    "LT": ("LT-NNNNN", r"^(?:LT-?)?\d{5}$"),
    "LV": ("LV-NNNN", r"^(?:LV-?)?\d{4}$"),
    "EE": ("NNNNN", r"^\d{5}$"),
    "GR": ("NNN NN", r"^\d{3}\s?\d{2}$"),
    "TR": ("NNNNN", r"^\d{5}$"),
    "CA": ("A9A 9A9", r"^[A-Z]\d[A-Z]\s?\d[A-Z]\d$"),
    "AU": ("NNNN", r"^\d{4}$"),
}

_POSTCODE_RE = {iso: re.compile(rx) for iso, (_, rx) in POSTCODE_FORMATS.items()}

# Regex that matches a postcode-like token in free text (for features/validation)
ANY_POSTCODE_RES = {iso: re.compile(rx.replace("^", "").replace("$", "")) for iso, (_, rx) in POSTCODE_FORMATS.items()}


def validate_postcode(raw: str, iso: str | None) -> bool:
    if not raw or not iso or iso not in _POSTCODE_RE:
        return False
    return bool(_POSTCODE_RE[iso].match(raw.strip().upper()))


def canonicalize_postcode(raw: str, iso: str | None = None) -> str:
    """Canonical formatting for a postcode given (optional) ISO2 country."""
    s = re.sub(r"\s+", " ", raw.strip().upper())
    compact = re.sub(r"[\s\-]", "", s)
    if iso == "PL" and compact.isdigit() and len(compact) == 5:
        return f"{compact[:2]}-{compact[2:]}"
    if iso == "US" and compact.isdigit():
        if len(compact) == 9:
            return f"{compact[:5]}-{compact[5:]}"
        return compact
    if iso == "GB" and len(compact) >= 5:
        return f"{compact[:-3]} {compact[-3:]}"
    if iso == "NL" and len(compact) == 6:
        return f"{compact[:4]} {compact[4:]}"
    if iso in {"CZ", "SK", "SE", "GR"} and compact.isdigit() and len(compact) == 5:
        return f"{compact[:3]} {compact[3:]}"
    if iso == "PT" and compact.isdigit() and len(compact) == 7:
        return f"{compact[:4]}-{compact[4:]}"
    if iso == "BR" and compact.isdigit() and len(compact) == 8:
        return f"{compact[:5]}-{compact[5:]}"
    if iso == "CA" and len(compact) == 6:
        return f"{compact[:3]} {compact[3:]}"
    if iso == "IE" and len(compact) == 7:
        return f"{compact[:3]} {compact[3:]}"
    if iso == "LT" and compact.isdigit() and len(compact) == 5:
        return f"LT-{compact}"
    if iso == "LV" and compact.isdigit() and len(compact) == 4:
        return f"LV-{compact}"
    if iso in {"DE", "FR", "ES", "IT", "UA", "FI", "HR", "TR", "EE", "RO", "AT", "CH", "BE", "NO", "DK", "HU", "BG", "AU"}:
        return compact if compact.isdigit() else s
    return s


def _letters(rng, n: int, exclude: str = "CIKMOV") -> str:
    alphabet = "".join(c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if c not in exclude)
    return "".join(rng.choice(alphabet) for _ in range(n))


def generate_postcode(iso: str, rng) -> str:
    if iso == "PL":
        return f"{rng.randint(0, 99):02d}-{rng.randint(0, 999):03d}"
    if iso == "US":
        if rng.random() < 0.2:
            return f"{rng.randint(0, 99999):05d}-{rng.randint(0, 9999):04d}"
        return f"{rng.randint(0, 99999):05d}"
    if iso == "GB":
        areas = ["SW", "M", "B", "CR", "DN", "E", "EC", "N", "NW", "SE", "W", "WC",
                 "LS", "BD", "BS", "CF", "EH", "G", "L", "NE", "NG", "OX", "RG",
                 "CV", "LE", "YO", "BN", "TA", "PL", "S", "HU", "DE", "ST"]
        area = rng.choice(areas)
        out = area + rng.choice("0123456789")
        if rng.random() < 0.55:
            out += rng.choice("0123456789") if rng.random() < 0.6 else _letters(rng, 1)
        # inward code: digit + 2 letters (excluding C I K M O V)
        return f"{out} {rng.randint(0, 9)}{_letters(rng, 2)}"
    if iso in {"DE", "FR", "ES", "IT", "UA", "FI", "HR", "TR", "EE"}:
        return f"{rng.randint(0, 99999):05d}"
    if iso in {"AT", "CH", "BE", "NO", "DK", "HU", "BG", "AU"}:
        return f"{rng.randint(0, 9999):04d}"
    if iso == "NL":
        return f"{rng.randint(1000, 9999)} {_letters(rng, 2)}"
    if iso in {"CZ", "SK"}:
        return f"{rng.randint(100, 999)} {rng.randint(10, 99)}"
    if iso == "SE":
        return f"{rng.randint(100, 999)} {rng.randint(10, 99)}"
    if iso == "GR":
        return f"{rng.randint(100, 999)} {rng.randint(10, 99)}"
    if iso == "PT":
        return f"{rng.randint(1000, 9999)}-{rng.randint(100, 999)}"
    if iso == "BR":
        return f"{rng.randint(10000, 99999)}-{rng.randint(100, 999)}"
    if iso == "RO":
        return f"{rng.randint(100000, 999999)}"
    if iso == "CA":
        return f"{_letters(rng, 1)}{rng.randint(0, 9)}{_letters(rng, 1)} {rng.randint(0, 9)}{_letters(rng, 1)}{rng.randint(0, 9)}"
    if iso == "IE":
        return f"{_letters(rng, 1)}{rng.randint(10, 99)} {_letters(rng, 1)}{rng.randint(100, 999)}"
    if iso == "LT":
        return f"LT-{rng.randint(10000, 99999)}"
    if iso == "LV":
        return f"LV-{rng.randint(1000, 9999)}"
    return f"{rng.randint(10000, 99999)}"
