"""CLI: python -m address_extract [text] or pipe text via stdin."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .pipeline import extract


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract teleaddress data from text.")
    ap.add_argument("text", nargs="*", help="Input text (if omitted, read stdin)")
    ap.add_argument("--model-dir", type=Path, default=None)
    ap.add_argument("--compact", action="store_true")
    args = ap.parse_args()
    if args.text:
        text = " ".join(args.text)
    else:
        text = sys.stdin.read()
    res = extract(text, model_dir=args.model_dir)
    if args.compact:
        print(json.dumps(res["records"], ensure_ascii=False))
    else:
        print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
