"""Reproduce the aggregate comparison in Figure 2 from local, pre-adjudication data."""
import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path


def clean(text):
    return " ".join(text.lower().split())


def wilson(matches, total):
    z = 1.96
    p = matches / total
    center = p + z**2 / (2 * total)
    radius = z * math.sqrt(p * (1 - p) / total + z**2 / (4 * total**2))
    return [round(100 * (center + sign * radius) / (1 + z**2 / total), 1)
            for sign in (-1, 1)]


def compare(cases, key):
    fields = {"concept": "outcome_normalized", "category": "outcome_category",
              "assessment": "outcome_coa_type"}
    reviewers = {"Florent": "FP", "Patrick": "PP"}
    ids = {r["case"] for r in cases}
    if len(cases) != 150 or len(ids) != 150 or len({key[i]["nct_id"] for i in ids}) != 150:
        raise ValueError("Expected 150 distinct audit cases and trials")
    counts = Counter()
    matches = Counter()
    pairs = Counter()
    for row in cases:
        source = key[row["case"]]
        pair = row["pair"].split(" / ")
        if len(set(pair)) != 2 or len(pair) != 2:
            raise ValueError("Expected two distinct reviewers")
        pairs[tuple(sorted(pair))] += 1
        for side, person in zip(("first", "second"), pair):
            if person not in reviewers:
                continue
            code = reviewers[person]
            counts[code] += 1
            for field, column in fields.items():
                a, b = clean(row[side + "_" + field]), clean(source[column])
                if not a or not b:
                    raise ValueError("Missing rating or assignment")
                matches[field, code] += int(a == b)
    if counts != {"FP": 100, "PP": 100} or pairs[("Florent", "Patrick")] != 50:
        raise ValueError("Unexpected reviewer allocation")
    for field in fields:
        for code in reviewers.values():
            n, k = counts[code], matches[field, code]
            yield [field, code, k, n, *wilson(k, n)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("key", type=Path)
    args = parser.parse_args()
    with args.cases.open(encoding="utf-8-sig", newline="") as handle:
        cases = list(csv.DictReader(handle))
    key = {r["id"]: r for r in json.loads(args.key.read_text(encoding="utf-8"))}
    rows = list(compare(cases, key))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["field", "reviewer", "matches", "n", "lower95_pct", "upper95_pct"])
    writer.writerows(rows)
