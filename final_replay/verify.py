"""Verify public replay with Python 3.11+ from any working directory."""
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re

root = Path(__file__).resolve().parent
for item in (root / "SHA256SUMS").read_text().splitlines():
    digest, file = item.split(maxsplit=1)
    with (root / file).open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == digest, file

def table(file):
    with (root / file).open() as f:
        return list(csv.DictReader(f))

titles, raw, seen = set(), set(), set()
names, pairs = Counter(), Counter()
trials = defaultdict(set)
with gzip.open(root / "outcomes.jsonl.gz", "rt") as f:
    for line in f:
        n, title, name, cat = json.loads(line)
        assert re.fullmatch("NCT[0-9]{8}", n) and (n, title) not in seen
        seen.add((n, title))
        titles.add(title)
        raw.add(name)
        names[re.sub(r"(?<=[a-z])[–‑‐-](?=[a-z])", " ", " ".join(name.casefold().split()))] += 1
        pairs[cat] += 1
        trials[cat].add(n)
assert len(seen) == 467903 and len(titles) == 390228
assert len(set.union(*trials.values())) == 73427 and len(pairs) == 23
assert pairs["Unclear"] == 1426
assert (len(raw),len(names),sum(n==1 for n in names.values())) == (259875,233199,194885)
assert sum(n for _,n in names.most_common(100)) == 74215
assert [n for _,n in names.most_common(10)] == [6689,6343,6228,5032,4302,2598,2183,2077,1941,1677]
registry = table("registry.csv")
assert len({(r["group"],r["category"]) for r in registry}) == len(registry) == 759
for row in registry:
    for unit in ["trial","pair"]:
        assert abs(float(row[unit+"_pct"]) - 100*int(row[unit+"s"])/int(row["total_"+unit+"s"])) < 1e-7
    if row["group"] == "Overall":
        cat = row["category"]
        assert len(trials[cat]) == int(row["trials"]) and pairs[cat] == int(row["pairs"])
for r in table("oncology.csv"):
    assert abs(100*int(r["either"])/int(r["survival_trials"])-float(r["percentage"])) < 1e-7
assert [(int(r["either"]),int(r["survival_trials"])) for r in table("oncology.csv")] == [(539,5343),(572,1608),(1435,9893)]
print("Verified 467,903 distinct pairs, 73,427 trials, Table 2A counts, overall categories and aggregate arithmetic.")
