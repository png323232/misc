#!/usr/bin/env python3
"""Show which characters were hard to predict, and so cost the most space.

    python explain.py tests/repetitive.sh
"""
import math
import sys
from pathlib import Path

import pysqueeze


def byte_costs(data):
    """Return the cost in bits of every byte."""
    model = pysqueeze.Predictor()
    costs = []
    for byte in data:
        cost = 0.0
        for i in range(7, -1, -1):
            bit = (byte >> i) & 1
            p = model.predict() / 4096
            cost -= math.log2(p if bit else 1 - p)
            model.update(bit)
        costs.append(cost)
    return costs


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: python explain.py FILE")
    data = Path(sys.argv[1]).read_bytes()
    costs = byte_costs(data)
    print("bits  line   (^ = over 2 bits, # = over 5 bits)\n")
    pos = 0
    for line in data.splitlines(keepends=True):
        c = costs[pos:pos + len(line)]
        pos += len(line)
        text = "".join(chr(b) if 32 <= b < 127 else " " for b in line)
        marks = "".join("#" if x > 5 else "^" if x > 2 else " " for x in c)
        print(f"{sum(c):5.0f} {text}".rstrip())
        if marks.strip():
            print(f"      {marks}".rstrip())
    print(f"\n{len(data):,} bytes in, about {sum(costs) / 8:,.0f} bytes out")


if __name__ == "__main__":
    main()
