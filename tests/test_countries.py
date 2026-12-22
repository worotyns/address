import random

from address_extract.countries import (
    COUNTRIES,
    canonicalize_postcode,
    generate_postcode,
    resolve_country,
    validate_postcode,
)


def test_resolve_country_aliases():
    assert resolve_country("Poland") == "PL"
    assert resolve_country("Polska") == "PL"
    assert resolve_country("RP") == "PL"
    assert resolve_country("pl") == "PL"
    assert resolve_country("Deutschland") == "DE"
    assert resolve_country("Niemcy") == "DE"
    assert resolve_country("United Kingdom") == "GB"
    assert resolve_country("Wielka Brytania") == "GB"
    assert resolve_country("USA") == "US"
    assert resolve_country("Stany Zjednoczone") == "US"
    assert resolve_country("Україна") == "UA"
    assert resolve_country("Rzeczpospolita Polska") == "PL"
    assert resolve_country("Atlantyda") is None


def test_postcodes_generated_are_valid_per_country():
    rng = random.Random(123)
    for iso in COUNTRIES:
        for _ in range(40):
            pc = generate_postcode(iso, rng)
            assert validate_postcode(pc, iso), f"{iso}: {pc}"
            assert validate_postcode(canonicalize_postcode(pc, iso), iso)


def test_postcode_canonicalization():
    assert canonicalize_postcode("00001", "PL") == "00-001"
    assert canonicalize_postcode("00-001", "PL") == "00-001"
    assert canonicalize_postcode("123456789", "US") == "12345-6789"
    assert canonicalize_postcode("SW1A1AA", "GB") == "SW1A 1AA"
    assert canonicalize_postcode("1234ab", "NL") == "1234 AB"
    assert canonicalize_postcode("12345", "CZ") == "123 45"
    assert validate_postcode("00-001", "PL")
    assert validate_postcode("SW1A 1AA", "GB")
    assert not validate_postcode("00-001", "US")


def test_country_metadata_complete():
    for iso, meta in COUNTRIES.items():
        assert len(iso) == 2 and iso.isupper()
        for key in ("name", "iso3", "calling", "lang", "style", "aliases", "regions"):
            assert meta.get(key), f"{iso} missing {key}"
        assert iso in [resolve_country(a) for a in meta["aliases"] + [iso, meta["iso3"]]]
