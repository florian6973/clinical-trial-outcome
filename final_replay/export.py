"""Export only final name and category for keys in the existing public release."""
import csv, gzip, hashlib, json, re, sys
from itertools import zip_longest
from pathlib import Path

here = Path(__file__).resolve().parent
public = here.parent / "publication_data/release/linked_outcome_records.csv.gz"
digest = "ab3fdcfbd3812a56e850684c011b554a8a1106c6c04320cd1bbafae56412d3b8"
if __name__ == "__main__":
    source = Path(sys.argv[1])
    tmp = here / "outcomes.tmp"
    sha = hashlib.sha256()
    with gzip.open(public, "rt") as baseline, gzip.open(source) as replay, tmp.open("wb") as raw:
        with gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0, compresslevel=6) as out:
            for j, (row, line) in enumerate(zip_longest(csv.DictReader(baseline), replay)):
                sha.update(line)
                key, n, title, name, category, _, _ = json.loads(line)
                assert key == f"R{j:06d}" and (row["nct_id"], row["aact_outcome_title"]) == (n,title)
                assert name.strip() and not re.search(r"@[\w-]+\.[a-z]{2,}|^\d{6,18}$|/Users/|/home/|https?://|\bSNOMED\b", name, re.I), j
                out.write((json.dumps([n,title,name,category or "Unclear"],ensure_ascii=False)+"\n").encode())
    assert j == 467902 and sha.hexdigest() == digest
    tmp.replace(here / "outcomes.jsonl.gz")
