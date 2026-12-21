"""Run with python paired_agreement.py JAMIA_review_150_cases.xlsx output_dir.

Requires openpyxl. Read original ratings only. Never use final decisions as ratings.
"""
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path
from statistics import NormalDist

from openpyxl import load_workbook

FIELDS = ("concept", "category", "assessment")


def normalize(text):
    return " ".join(text.casefold().split())


def wilson(matches, n):
    z = NormalDist().inv_cdf(0.975)
    center = matches + z*z/2
    radius = z * math.sqrt(matches*(n-matches)/n + z*z/4)
    return [round(100*(center + sign*radius)/(n + z*z), 1) for sign in (-1, 1)]


def agreement(pairs):
    report = {}
    for index, field in enumerate(FIELDS):
        left = [normalize(a[index]) for a, b in pairs]
        right = [normalize(b[index]) for a, b in pairs]
        n = len(pairs)
        hits = sum(x == y for x, y in zip(left, right))
        result = dict(matches=hits, n=n, wilson95_percent=wilson(hits, n))
        if field == "concept":
            result["verbatim"] = sum(a[0] == b[0] for a, b in pairs)
        else:
            counts = Counter(right)
            expected = sum(counts[x] for x in left) / n**2
            result["kappa"] = round((hits/n - expected)/(1-expected), 3) if expected < 1 else None
        report[field] = result
    return report


def analyze(path, output):
    book = load_workbook(path, read_only=True, data_only=True)
    groups = {"Florent / Patrick": [], "James / Florent": [], "James / Patrick": []}
    james = {row[0]: row[5:8] for row in book["James"].iter_rows(min_row=5, values_only=True) if row[0]}
    seen = set()
    records = []
    for sheet in ("Pair review", "James pairs"):
        for row in book[sheet].iter_rows(min_row=5, values_only=True):
            case = row[0]
            if not case:
                continue
            shared = sheet == "Pair review"
            pair = "Florent / Patrick" if shared else "James / " + row[1]
            a = row[3:9:2] if shared else james[case]
            b = row[4:9:2]
            if case in seen or not all(isinstance(s, str) and s.strip() for s in a+b):
                raise ValueError(f"Duplicate case or missing rating: {case}")
            seen.add(case)
            groups[pair].append((a,b))
            differences = [k for k,x,y in zip(FIELDS,a,b) if normalize(x) != normalize(y)]
            status = "match" if not differences else "concept only" if differences == ["concept"] else "category or assessment"
            records.append([case, pair, status, ", ".join(differences), *a, *b])
    if len(james) != 100 or any(len(group) != 50 for group in groups.values()):
        raise ValueError("Expected 100 James ratings and three distinct pairs of 50 cases")
    output.mkdir(parents=True, exist_ok=True)
    report = {k:agreement(v) for k,v in groups.items()}
    (output/"agreement.json").write_text(json.dumps(report,indent=2)+"\n", encoding="utf-8")
    with (output/"cases.csv").open("w",newline="",encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case","pair","status","differences"]+[f"{side}_{field}" for side in ("first","second") for field in FIELDS])
        writer.writerows(sorted(records))


if __name__ == "__main__":
    analyze(Path(sys.argv[1]), Path(sys.argv[2]))
