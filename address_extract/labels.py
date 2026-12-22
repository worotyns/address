"""Label inventory for token classification."""

ENTITY_TYPES = [
    "STREET",
    "HOUSE",
    "FLAT",
    "CITY",
    "REGION",
    "POSTCODE",
    "COUNTRY",
    "COUNTRY_CODE",
    "PHONE",
    "FIRST_NAME",
    "LAST_NAME",
]

LABELS = ["O"] + [f"{p}-{e}" for e in ENTITY_TYPES for p in ("B", "I")]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for l, i in LABEL2ID.items()}

# Fields that may be emitted as a single entity span
FIELD_TYPES = ENTITY_TYPES
