#!/usr/bin/env python3
"""Read a CSV of findings and list them by SLA due date.

Expected columns: asset, environment, trurisk, qds, first_found (YYYY-MM-DD)
"""
import csv
import sys
from datetime import date, timedelta

# (environment, high-risk asset?) -> days allowed for QDS critical, high, medium
SLA_DAYS = {
    ("external", True): (3, 14, 60),
    ("external", False): (5, 21, 75),
    ("internal", True): (7, 30, 90),
    ("internal", False): (14, 45, None),
}


def qds_band(qds):
    """Return 0 for critical, 1 for high, 2 for medium, None for low."""
    if qds >= 90:
        return 0
    if qds >= 70:
        return 1
    if qds >= 40:
        return 2
    return None


def due_date(row):
    """Return the due date, or None if it belongs in the patch cycle."""
    band = qds_band(int(row["qds"]))
    if band is None:
        return None
    environment = row["environment"].strip().lower()
    high_risk = int(row["trurisk"]) >= 700
    days = SLA_DAYS[(environment, high_risk)][band]
    if days is None:
        return None
    return date.fromisoformat(row["first_found"]) + timedelta(days=days)


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: sla_report.py findings.csv")

    scheduled = []
    patch_cycle = 0
    with open(sys.argv[1], newline="") as f:
        for row in csv.DictReader(f):
            due = due_date(row)
            if due is None:
                patch_cycle += 1
            else:
                scheduled.append((due, row))

    scheduled.sort(key=lambda item: (
        item[0],
        item[1]["environment"].strip().lower() != "external",
        -int(item[1]["trurisk"]),
        -int(item[1]["qds"]),
    ))

    today = date.today()
    for due, row in scheduled:
        status = "OVERDUE" if due < today else "open"
        print(f"{due}  {status:8} {row['asset']:20} QDS {row['qds']}")
    print(f"\n{len(scheduled)} with a deadline, {patch_cycle} in the patch cycle")


if __name__ == "__main__":
    main()
