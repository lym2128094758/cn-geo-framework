import math
import re
import unicodedata
from collections import Counter
from statistics import fmean

MARK = re.compile(r"【\s*来源[^】\n]*】")
VALID = re.compile(r"【\s*来源\s*([0-9]+)\s*】")
# Consume contiguous suffix citations before starting the following sentence.
BOUNDARY = re.compile(
    r"(?:[。！？!?]+|(?<!\d)\.(?!\d)|(?<=\d)\.(?!\d))" r'[”」』"]*(?:【[^】\n]*】)*|\n+'
)


def han_count(text):
    return sum(
        unicodedata.name(ch, "").startswith(
            ("CJK UNIFIED IDEOGRAPH", "CJK COMPATIBILITY IDEOGRAPH")
        )
        or ch == "〇"
        for ch in text
    )


def sentences(text):
    start = 0
    for match in BOUNDARY.finditer(text):
        piece = text[start : match.end()].strip()
        if piece:
            yield piece
        start = match.end()
    if text[start:].strip():
        yield text[start:].strip()


def visibility(text, k, target):
    parts = list(sentences(text))
    counts = Counter()
    numerator = denominator = 0.0
    unknown = []
    for j, part in enumerate(parts):
        sources = set()
        for mark in MARK.findall(part):
            match = VALID.fullmatch(mark)
            source = int(match[1]) if match else 0
            if 1 <= source <= k:
                sources.add(source)
                counts[source] += 1
            else:
                unknown.append(mark)
        mass = han_count(MARK.sub("", part)) * math.exp(-j / len(parts))
        denominator += mass
        if target in sources:
            numerator += mass / len(sources)
    cs = counts[target] / counts.total() if counts else 0.0
    paws = numerator / denominator if denominator else None
    return {
        "CS": cs,
        "PAWS": paws,
        "V": 0.7 * paws + 0.3 * cs if paws is not None else None,
        "unknown": unknown,
        "citations": counts[target],
        "all_citations": counts.total(),
    }


def average(values):
    values = [v for v in values if v is not None]
    return fmean(values) if values else None


def agreement(votes):
    """Nominal Krippendorff alpha for complete pairs; retain undefined alpha."""
    if not votes:
        return None, None
    labels = Counter(
        label for left, right in votes for label in (left["label"], right["label"])
    )
    total = labels.total()
    expected = (total * total - sum(n * n for n in labels.values())) / (
        total * (total - 1)
    )
    observed = sum(a["label"] != b["label"] for a, b in votes) / len(votes)
    flips = sum(set(a["sources"]) != set(b["sources"]) for a, b in votes) / len(votes)
    return (1 - observed / expected if expected else None), flips
