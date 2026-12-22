from address_extract.assemble import _json_org_names, assemble_records


def _span(text, sub, typ, occurrence=0):
    start = -1
    for _ in range(occurrence + 1):
        start = text.index(sub, start + 1)
    return {"start": start, "end": start + len(sub), "type": typ, "text": sub}


def test_company_name_in_jsonld_is_not_a_person():
    text = (
        '{"@context":"https://schema.org","@type":"LocalBusiness","name":"Piekarnia Smak",'
        '"address":{"@type":"PostalAddress","streetAddress":"ul. Polna 8","postalCode":"31-001",'
        '"addressLocality":"Kraków","addressCountry":"PL"},"telephone":"+48123456789"}'
    )
    assert _json_org_names(text) == {"Piekarnia Smak"}
    spans = [
        _span(text, "Piekarnia", "FIRST_NAME"),
        _span(text, "Smak", "LAST_NAME"),
        _span(text, "Polna", "STREET"),
        _span(text, "8", "HOUSE"),
        _span(text, "31-001", "POSTCODE"),
        _span(text, "Kraków", "CITY"),
        _span(text, "PL", "COUNTRY_CODE"),
        _span(text, "+48123456789", "PHONE"),
    ]
    recs = assemble_records(text, spans)
    assert len(recs) == 1
    assert recs[0]["firstName"] is None and recs[0]["lastName"] is None
    assert recs[0]["city"] == "Kraków"


def test_person_inside_person_object_is_kept():
    text = '{"@type":"Organization","name":"Acme Sp. z o.o.","founder":{"@type":"Person","name":"Jan Kowalski"}}'
    assert _json_org_names(text) == {"Acme Sp. z o.o."}
    spans = [
        _span(text, "Acme Sp. z o.o.", "LAST_NAME"),
        _span(text, "Jan", "FIRST_NAME"),
        _span(text, "Kowalski", "LAST_NAME"),
    ]
    recs = assemble_records(text, spans)
    assert recs[0]["firstName"] == "Jan"
    assert recs[0]["lastName"] == "Kowalski"


def test_suite_number_after_house_is_a_flat():
    text = "456 Oak Avenue, Suite 200\nAustin, TX 78701"
    spans = [
        _span(text, "456", "HOUSE"),
        _span(text, "Oak Avenue", "STREET"),
        _span(text, "200", "HOUSE"),
        _span(text, "Austin", "CITY"),
        _span(text, "TX", "REGION"),
        _span(text, "78701", "POSTCODE"),
    ]
    recs = assemble_records(text, spans)
    assert len(recs) == 1
    r = recs[0]
    assert r["house"] == "456" and r["flat"] == "200"
    assert r["street"] == "Oak Avenue"
    assert r["region"] == "TX"
    assert r["countryCode"] == "US"


def test_unit_prefix_is_a_flat_and_house_kept():
    text = "Unit 5, 12 High Street\nLondon SW1A 1AA"
    spans = [
        _span(text, "5", "FLAT"),
        _span(text, "12", "HOUSE"),
        _span(text, "High Street", "STREET"),
        _span(text, "London", "CITY"),
        _span(text, "SW1A 1AA", "POSTCODE"),
    ]
    recs = assemble_records(text, spans)
    assert len(recs) == 1
    assert recs[0]["house"] == "12" and recs[0]["flat"] == "5"
    assert recs[0]["city"] == "London"
    assert recs[0]["countryCode"] == "GB"


def test_two_flat_labels_before_street_give_unit_and_house():
    text = "Unit 5, 12 High Street\nLondon SW1A 1AA"
    spans = [
        _span(text, "5", "FLAT"),
        _span(text, "12", "FLAT"),
        _span(text, "High Street", "STREET"),
        _span(text, "London", "CITY"),
        _span(text, "SW1A 1AA", "POSTCODE"),
    ]
    recs = assemble_records(text, spans)
    assert len(recs) == 1
    assert recs[0]["house"] == "12" and recs[0]["flat"] == "5"
    assert recs[0]["street"] == "High Street"


def test_digit_leading_region_span_is_a_flat():
    text = "Calle Mayor 25, 3ºB\n28013 Madrid\nEspaña"
    spans = [
        _span(text, "Calle Mayor", "STREET"),
        _span(text, "25", "HOUSE"),
        _span(text, "3ºB", "REGION"),
        _span(text, "28013", "POSTCODE"),
        _span(text, "Madrid", "CITY"),
        _span(text, "España", "COUNTRY"),
    ]
    recs = assemble_records(text, spans)
    assert len(recs) == 1
    assert recs[0]["flat"] == "3ºB" and recs[0]["region"] is None


def test_tiny_postcode_after_office_word_becomes_flat():
    text = "вул. Хрещатик 22, офіс 5\n01001 Київ"
    spans = [
        _span(text, "Хрещатик", "STREET"),
        _span(text, "22", "HOUSE"),
        _span(text, "5", "POSTCODE"),
        _span(text, "01001", "POSTCODE"),
        _span(text, "Київ", "CITY"),
    ]
    recs = assemble_records(text, spans)
    assert len(recs) == 1
    r = recs[0]
    assert r["flat"] == "5"
    assert r["postCode"] == "01001"
    assert r["city"] == "Київ"
    assert r["countryCode"] == "UA"


def test_city_with_trailing_region_code_is_split():
    text = "88 Queen Street, Brisbane QLD 4000"
    spans = [
        _span(text, "88", "HOUSE"),
        _span(text, "Queen Street", "STREET"),
        _span(text, "Brisbane QLD", "CITY"),
        _span(text, "4000", "POSTCODE"),
    ]
    recs = assemble_records(text, spans)
    assert recs[0]["city"] == "Brisbane"
    assert recs[0]["region"] == "QLD"


def test_first_and_last_name_from_split_fields_are_combined():
    text = "First name: Jan\nLast name: Kowalski\nPhone: +48 601 234 567"
    spans = [
        _span(text, "Jan", "FIRST_NAME"),
        _span(text, "Kowalski", "LAST_NAME"),
        _span(text, "+48 601 234 567", "PHONE"),
    ]
    recs = assemble_records(text, spans)
    assert len(recs) == 1
    assert recs[0]["firstName"] == "Jan" and recs[0]["lastName"] == "Kowalski"
    assert recs[0]["phoneNumber"] == "+48601234567"


def test_house_flat_combined_token_is_split():
    text = "ul. Marszałkowska 12/3, 00-001 Warszawa"
    spans = [
        _span(text, "Marszałkowska", "STREET"),
        _span(text, "12/3", "HOUSE"),
        _span(text, "00-001", "POSTCODE"),
        _span(text, "Warszawa", "CITY"),
    ]
    recs = assemble_records(text, spans)
    r = recs[0]
    assert r["house"] == "12" and r["flat"] == "3"
    assert r["street"] == "Marszałkowska"
    assert r["countryCode"] == "PL"


def test_spurious_phone_span_dropped():
    text = "Szkolenie 12.05.2024 godz. 10:30."
    spans = [_span(text, ".", "PHONE")]
    assert assemble_records(text, spans) == []
