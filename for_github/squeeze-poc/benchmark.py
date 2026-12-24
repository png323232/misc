#!/usr/bin/env python3
"""Check that files survive a round trip, then compare sizes with gzip and xz.

    python benchmark.py                 uses the files in tests/
    python benchmark.py my.py other.sh  uses your own files

zstd is included if the "zstandard" package is installed.
"""
import gzip
import lzma
import os
import random
import sys
import time
from pathlib import Path

import pysqueeze

try:
    import zstandard
except ImportError:
    zstandard = None


def check_edge_cases():
    rng = random.Random(1)
    cases = [b"", b"a", b"\0", b"\xff" * 3000, b"\0" * 3000, b"ab" * 2000,
             bytes(range(256)) * 8, os.urandom(3000),
             "caf\u00e9 \u65e5\u672c\r\n".encode() * 50]
    cases += [bytes(rng.choices(b"ab \n", k=rng.randint(1, 60)))
              for _ in range(200)]
    cases += [rng.randbytes(rng.randint(1, 40)) for _ in range(200)]
    for data in cases:
        for prime in (b"", b"hello world"):
            if pysqueeze.decompress(pysqueeze.compress(data, prime), prime) != data:
                sys.exit(f"FAILED round trip: {data[:40]!r}")
    print(f"{len(cases)} edge cases: all came back identical\n")


def main():
    paths = [Path(p) for p in sys.argv[1:]]
    if not paths:
        folder = Path(__file__).resolve().parent / "tests"
        paths = sorted(p for p in folder.iterdir() if p.is_file())
    check_edge_cases()
    print(f"{'file':20}{'original':>10}{'gzip':>8}{'xz':>8}{'zstd':>8}"
          f"{'squeeze':>9}{'time':>8}")
    for path in paths:
        data = path.read_bytes()
        start = time.perf_counter()
        packed = pysqueeze.compress(data)
        seconds = time.perf_counter() - start
        if pysqueeze.decompress(packed) != data:
            sys.exit(f"FAILED round trip: {path}")
        zstd = (len(zstandard.ZstdCompressor(level=19).compress(data))
                if zstandard else "-")
        print(f"{path.name:20}{len(data):10,}{len(gzip.compress(data, 9)):8,}"
              f"{len(lzma.compress(data)):8,}{zstd:>8}{len(packed):9,}"
              f"{seconds:7.1f}s")
    print("\nAll files came back identical.")


if __name__ == "__main__":
    main()
