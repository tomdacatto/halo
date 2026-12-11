"""How a reply is compared with a poster's label: field normalization, JSON parsing and the metrics."""

import calendar
import json
import re
import unicodedata

from generate import FIELDS

MONTHS = {name.lower()[:3]: number for number, name in enumerate(calendar.month_name) if name}
SIGNS = {"€": "EUR", "$": "USD", "£": "GBP", "eur": "EUR", "usd": "USD", "gbp": "GBP"}


def _plain(value):
    text = unicodedata.normalize("NFKD", value.casefold().replace("&", " and "))
    text = "".join(c for c in text if not unicodedata.combining(c))
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text).split())


def _names_month(word):
    return calendar.month_name[MONTHS[word[:3]]].lower().startswith(word)


def _unambiguous(first, second):
    """Return (month, day) of two numbers that can be read in one order only, else None."""
    if second > 12 >= first:
        return first, second
    if first > 12 >= second:
        return second, first
    return (first, second) if first == second else None


def _date(value):
    """Return "YYYY-MM-DD" or "MM-DD" for the common ways to write a date, else the plain text."""
    text = value.strip().lower()
    if found := re.fullmatch(r"(?:(\d{4})-)?(\d{1,2})-(\d{1,2})", text):
        year, month, day = found.groups()
    elif found := re.fullmatch(r"(\d{1,2})\.(\d{1,2})\.(\d{4})?", text):
        day, month, year = found.groups()
    elif found := re.fullmatch(r"(\d{1,2})[-/.](\d{1,2})(?:[-/.](\d{4}))?\.?", text):
        order = _unambiguous(int(found[1]), int(found[2]))
        if not order:
            return _plain(value)
        (month, day), year = order, found[3]
    else:
        words = re.findall(r"[a-z]+|\d+", re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", text))
        months = [MONTHS[w[:3]] for w in words if w[:3] in MONTHS and _names_month(w)]
        numbers = [int(w) for w in words if w.isdigit()]
        days = [n for n in numbers if n <= 31]
        if len(months) != 1 or len(days) != 1:
            return _plain(value)
        month, day = months[0], days[0]
        year = next((n for n in numbers if n > 1000), None)
    short = f"{int(month):02d}-{int(day):02d}"
    return f"{year}-{short}" if year else short


def _time(value):
    found = re.fullmatch(r"\s*(\d{1,2})(?:[:.h](\d{2}))?\s*([ap])?\.?(?:m\.?)?\s*", value.lower())
    if not found:
        return _plain(value)
    hour, minute, half = int(found[1]), int(found[2] or 0), found[3]
    if half:
        hour = hour % 12 + (12 if half == "p" else 0)
    return f"{hour:02d}:{minute:02d}"


def _price(value):
    text = value.casefold()
    if "free" in text or text.strip() == "0":
        return "free"
    amounts = re.findall(r"\d+(?:[.,]\d{1,2})?", text)
    currencies = {code for sign, code in SIGNS.items() if sign in text}
    if "¢" in text and len(amounts) == 1 and not currencies:
        return f"{float(amounts[0]) / 100:.2f} USD"
    if len(amounts) != 1 or len(currencies) != 1:
        return _plain(value)
    return f"{float(amounts[0].replace(',', '.')):.2f} {currencies.pop()}"


NORMALIZERS = {
    "title": _plain,
    "date": _date,
    "start_time": _time,
    "venue": _plain,
    "address": _plain,
    "price": _price,
}


def normalize(field, value):
    """Return the comparable form of one field, or None for a missing value."""
    if value is None or str(value).strip().casefold() in ("", "null", "none", "n/a"):
        return None
    return NORMALIZERS[field](str(value))


def parse_reply(reply):
    """Return the first JSON object in ``reply``, or None if it holds none."""
    start = reply.find("{")
    while start != -1:
        try:
            value, _ = json.JSONDecoder().raw_decode(reply, start)
        except json.JSONDecodeError:
            start = reply.find("{", start + 1)
            continue
        return value if isinstance(value, dict) else None
    return None


def score(labels, replies):
    """Return field accuracy, whole-poster accuracy and the error kinds over all posters."""
    correct = dict.fromkeys(FIELDS, 0)
    whole = unreadable = invented = absent = 0
    for label, reply in zip(labels, replies, strict=True):
        parsed = parse_reply(reply)
        unreadable += parsed is None
        hits = 0
        for field in FIELDS:
            wanted = normalize(field, label[field])
            got = normalize(field, parsed.get(field)) if parsed is not None else None
            hit = parsed is not None and got == wanted
            correct[field] += hit
            hits += hit
            if wanted is None:
                absent += 1
                invented += got is not None
        whole += hits == len(FIELDS)
    count = len(labels)
    return {
        "posters": count,
        "field_accuracy": round(sum(correct.values()) / (count * len(FIELDS)), 4),
        "whole_poster_accuracy": round(whole / count, 4),
        "per_field": {field: round(correct[field] / count, 4) for field in FIELDS},
        "invented_rate_on_absent_fields": round(invented / absent, 4) if absent else None,
        "unreadable_replies": unreadable,
    }
