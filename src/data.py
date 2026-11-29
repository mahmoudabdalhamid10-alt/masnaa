"""Load the SMS spam corpus and build the three streams the platform needs."""
from __future__ import annotations

import csv
import os
import random
from dataclasses import dataclass

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(HERE, "data", "SMSSpamCollection")


@dataclass
class Example:
    text: str
    label: int


def load():
    rows = []
    with open(RAW, newline="", encoding="utf-8", errors="replace") as fh:
        for label, text in csv.reader(fh, delimiter="\t"):
            rows.append(Example(text=text, label=1 if label.strip() == "spam" else 0))
    return rows


def split(rows, seed: int = 7):
    rng = random.Random(seed)
    shuffled = rows[:]
    rng.shuffle(shuffled)
    cut = int(len(shuffled) * 0.7)
    return shuffled[:cut], shuffled[cut:]


def shifted(rows, seed: int = 11):
    """A stream from a different world: longer, more formal messages."""
    rng = random.Random(seed)
    out = []
    boiler = [
        "Please note this message was sent from a monitored device.",
        "Reference number {n}. This communication is archived for compliance.",
        "For assistance call our support line between 9 and 5.",
        "This notice supersedes any previous communication on the matter.",
    ]
    for row in rows:
        text = row.text
        if rng.random() < 0.7:
            text = text + " " + rng.choice(boiler).format(n=rng.randint(1000, 9999))
        label = row.label
        if rng.random() < 0.25:
            label = 1 - label
        out.append(Example(text=text, label=label))
    return out
