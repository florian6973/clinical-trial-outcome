import re
def parse_answer(raw):
    """Accept one unambiguous A-W label. Reject conflicting or ambiguous names."""
    parts = [line.strip() for line in raw.strip().splitlines() if line.strip()]
    if not parts or any(line.count('|') != 1 and not re.match(r"(?i)^letter *[|] *name *:", line) for line in parts):
        return ['', '']
    matches = [re.fullmatch(r'(?:letter\s*\|\s*name\s*:\s*)?([A-W])\s*\|\s*([^|]+)', line, re.I) for line in parts]
    if not all(matches):
        return ['', '']
    codes = {m[1].upper() for m in matches}
    names = {m[2].strip() for m in matches}
    return [next(iter(codes)) if len(codes)==1 else '', next(iter(names)) if len(names)==1 and len(codes)==1 else '']
