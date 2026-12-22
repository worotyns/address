"""Arbitrary-text teleaddress extraction (address, phone, person names)."""

from .pipeline import extract, extract_records, load_model

__all__ = ["extract", "extract_records", "load_model"]
__version__ = "0.1.0"
