"""Generate synthetic train/dev/test datasets."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from address_extract.data_generator import generate_dataset  # noqa: E402


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            # keep train files compact: drop records unless requested
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} examples -> {path} ({path.stat().st_size / 1048576:.1f} MB)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=18000)
    ap.add_argument("--dev", type=int, default=1200)
    ap.add_argument("--test", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "synthetic")
    args = ap.parse_args()

    t0 = time.time()
    splits = [
        ("train", args.seed, args.train),
        ("dev", args.seed + 1, args.dev),
        ("test", args.seed + 2, args.test),
    ]
    for name, seed, n in splits:
        t = time.time()
        rows = generate_dataset(seed, n)
        write_jsonl(args.out_dir / f"{name}.jsonl", rows)
        print(f"  {name}: {time.time() - t:.1f}s")
    print(f"Total {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
