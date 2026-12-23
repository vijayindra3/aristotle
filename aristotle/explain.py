"""Plain-English descriptions of detections and OCR text.

Deliberately rule-based: the same detections always give the same sentences, it needs no extra
model, and it is easy to test. (It is a port of the TypeScript layer in the mobile app.)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .pipeline import Detections

_IRREGULAR = {
    "person": "people", "sheep": "sheep", "bus": "buses", "sofa": "sofas",
    "diningtable": "dining tables", "pottedplant": "potted plants", "tvmonitor": "TV monitors",
    "aeroplane": "aeroplanes", "motorbike": "motorbikes",
}
_DISPLAY = {"diningtable": "dining table", "pottedplant": "potted plant", "tvmonitor": "TV monitor"}
_NUMBERS = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]


def display_name(label: str) -> str:
    return _DISPLAY.get(label, label)


def plural(noun: str) -> str:
    known = _IRREGULAR.get(noun)
    if known:
        return known
    noun = display_name(noun)
    if re.search(r"(s|x|z|ch|sh)$", noun):
        return noun + "es"
    if re.search(r"[^aeiou]y$", noun):
        return noun[:-1] + "ies"
    return noun + "s"


def count_phrase(count: int, noun: str) -> str:
    noun = display_name(noun)
    if count == 1:
        return f"{'an' if noun[0].lower() in 'aeiou' else 'a'} {noun}"
    return f"{_NUMBERS[count] if count <= 10 else count} {plural(noun)}"


def join_list(items: list[str]) -> str:
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + " and " + items[-1]


def confidence_word(score: float) -> str:
    return "very likely" if score >= 0.8 else "probably" if score >= 0.5 else "possibly"


def describe_position(box, width: float, height: float) -> str:
    cx, cy = (box[0] + box[2]) / 2 / width, (box[1] + box[3]) / 2 / height
    horizontal = "on the left" if cx < 1 / 3 else "on the right" if cx > 2 / 3 else "in the middle"
    vertical = "near the top" if cy < 1 / 3 else "near the bottom" if cy > 2 / 3 else ""
    return f"{horizontal}, {vertical}" if vertical else horizontal


@dataclass
class SceneSummary:
    headline: str
    details: list[str] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)

    def __str__(self) -> str:
        return " ".join([self.headline, *self.details])


def explain_scene(dets: Detections, labels: list[str], width: int, height: int, min_score: float = 0.3) -> SceneSummary:
    keep = [i for i, s in enumerate(dets.scores) if s >= min_score]
    if not keep:
        return SceneSummary("I couldn't make out any objects I know in this picture.")

    counts: dict[str, int] = {}
    for i in keep:
        name = labels[int(dets.labels[i])]
        counts[name] = counts.get(name, 0) + 1
    names = sorted(counts, key=lambda n: (-counts[n], n))
    headline = f"I can see {join_list([count_phrase(counts[n], n) for n in names])}."

    def area(i):
        b = dets.boxes[i]
        return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])

    biggest = max(keep, key=area)
    details = [
        f"The biggest thing is {count_phrase(1, labels[int(dets.labels[biggest])])}, "
        f"{describe_position(dets.boxes[biggest], width, height)} ({confidence_word(float(dets.scores[biggest]))})."
    ]
    unsure = sorted({labels[int(dets.labels[i])] for i in keep if dets.scores[i] < 0.5})
    if unsure:
        details.append(f"I'm less sure about the {join_list([display_name(n) for n in unsure])}.")
    return SceneSummary(headline, details, counts)


# --- text ----------------------------------------------------------------------------------

_PATTERNS = [
    ("email", re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")),
    ("url", re.compile(r"\b(?:https?://|www\.)\S+", re.I)),
    ("price", re.compile(r"[£$€₹]\s?\d[\d,]*(?:\.\d{1,2})?|\b\d[\d,]*(?:\.\d{2})?\s?(?:GBP|USD|EUR|INR)\b")),
    ("date", re.compile(
        r"\b\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}\b|\b\d{1,2}\s(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s\d{2,4}\b",
        re.I)),
    ("phone", re.compile(r"(?:\+\d{1,3}\s?)?(?:\(?\d{2,5}\)?[\s-]?)\d{3,4}[\s-]?\d{3,4}\b")),
]
_NOUN = {
    "price": ("a price", "prices"), "date": ("a date", "dates"), "email": ("an email address", "email addresses"),
    "url": ("a web address", "web addresses"), "phone": ("a phone number", "phone numbers"),
}


def extract_findings(text: str) -> list[tuple[str, str]]:
    taken: list[tuple[int, int]] = []
    found: list[tuple[str, str]] = []
    for kind, pattern in _PATTERNS:
        for m in pattern.finditer(text):
            if any(m.start() < e and m.end() > s for s, e in taken):
                continue
            taken.append((m.start(), m.end()))
            found.append((kind, m.group(0).strip()))
    return found


def explain_text(text: str) -> str:
    clean = re.sub(r"\s+", " ", text).strip()
    if not clean:
        return "I couldn't find any readable text."
    words = len(clean.split(" "))
    size = "just a few words" if words <= 5 else "a short piece of text" if words <= 40 else "a long piece of text"
    findings = extract_findings(clean)
    if not findings:
        return f"This is {size}, with nothing that looks like a price, date or contact detail."
    kinds: list[str] = []
    for kind, _ in findings:
        if kind not in kinds:
            kinds.append(kind)
    parts = [_NOUN[k][1 if sum(1 for f in findings if f[0] == k) > 1 else 0] for k in kinds]
    return f"This is {size}. It mentions {join_list(parts)}."
