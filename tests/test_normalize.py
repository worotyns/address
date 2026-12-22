from address_extract.normalize import (
    infer_country,
    normalize_country,
    normalize_house_flat,
    normalize_phone,
    normalize_postcode,
    normalize_street,
)


def test_phone_normalization_pl():
    p = normalize_phone("+48 501 234 567")
    assert p["number"] == "+48501234567"
    assert p["countryCode"] == "+48"
    assert p["type"] == "mobile"
    p2 = normalize_phone("22 123 45 67", region_hint="PL")
    assert p2["number"] == "+48221234567"
    assert p2["type"] == "landline"
    p3 = normalize_phone("0048 601 123 456")
    assert p3["number"] == "+48601123456"
    p4 = normalize_phone("tel:+4930123456")
    assert p4["number"] == "+4930123456"


def test_phone_us_format():
    p = normalize_phone("(201) 555-0123", region_hint="US")
    assert p["number"] == "+12015550123"
    assert p["countryCode"] == "+1"


def test_house_flat_split():
    assert normalize_house_flat("12/3", None) == ("12", "3")
    assert normalize_house_flat("12A m. 5", None) == ("12A", "5")
    assert normalize_house_flat("12", "5") == ("12", "5")
    assert normalize_house_flat("12", None) == ("12", None)


def test_street_prefix_stripped():
    assert normalize_street("ul. Marszałkowska") == "Marszałkowska"
    assert normalize_street("AL. Jerozolimskie") == "Jerozolimskie"
    assert normalize_street("вул. Хрещатик") == "Хрещатик"
    assert normalize_street("Ulica Polna") == "Polna"


def test_postcode_canonical_from_normalize():
    assert normalize_postcode("00001", "PL") == "00-001"
    assert normalize_postcode(" 12345 ", "DE") == "12345"


def test_country_normalization():
    assert normalize_country("Polska") == ("PL", "Poland")
    assert normalize_country("Niemcy") == ("DE", "Germany")
    assert normalize_country("UK") == ("GB", "United Kingdom")
    assert normalize_country("unknown") == (None, None)


def test_infer_country():
    assert infer_country("Warszawa", "00-001") == "PL"
    assert infer_country("Kraków", None) == "PL"
    assert infer_country("Berlin", "10115") == "DE"
    assert infer_country(None, "00-001") == "PL"
    assert infer_country("Warszawa", "00-001", ["+48501234567"]) == "PL"
    assert infer_country(None, "62704", region="IL") == "US"
    assert infer_country("Brisbane", "4000", region="QLD") == "AU"
