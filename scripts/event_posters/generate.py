"""Synthetic event posters and non-event notices with exact labels: prompt, renderer and writer.

The ``eval`` split draws from its own names, places, fonts, layouts, backgrounds, artwork and
notice wording, none of which the ``train`` split uses.
"""

import argparse
import calendar
import datetime
import io
import json
import math
import random
import urllib.parse
import urllib.request
from functools import lru_cache, partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from datasets import Dataset, Features, Image, List, Value
from PIL import Image as PILImage
from PIL import ImageDraw, ImageFilter, ImageFont, ImageOps

FIELDS = ("title", "date", "start_time", "venue", "address", "price")
PROMPT = (
    "Read this event poster and reply with one JSON object with exactly these keys: "
    '"title", "date", "start_time", "venue", "address", "price". '
    "Use null for anything the poster does not show.\n"
    "title: the name of the event, without a subtitle, author or presenter.\n"
    'date: "YYYY-MM-DD", or "MM-DD" if the poster shows no year. For several days, the first.\n'
    'start_time: 24-hour "HH:MM" when the event starts, not when doors or the box office open. '
    "For several start times, the first printed.\n"
    "venue: the name of the place. address: the street address of the venue.\n"
    'price: the full price at the door, not presale or student prices, as "<amount> <EUR|USD|GBP>", or "free". '
    "For seats at several prices, the lowest."
)

# OFL fonts from github.com/google/fonts at one commit. Display fonts draw titles only; body fonts hold
# the currency signs.
FONTS_COMMIT = "4662aa00aa3cbe69de11428b65ead922c2ab9683"
FONTS = {
    "train": {
        "display": (
            "anton/Anton-Regular.ttf",
            "bebasneue/BebasNeue-Regular.ttf",
            "lobster/Lobster-Regular.ttf",
            "archivoblack/ArchivoBlack-Regular.ttf",
            "pacifico/Pacifico-Regular.ttf",
            "abrilfatface/AbrilFatface-Regular.ttf",
            "bangers/Bangers-Regular.ttf",
            "rubikmonoone/RubikMonoOne-Regular.ttf",
            "alfaslabone/AlfaSlabOne-Regular.ttf",
        ),
        "body": (
            "oswald/Oswald[wght].ttf",
            "barlow/Barlow-Regular.ttf",
            "lato/Lato-Regular.ttf",
            "playfairdisplay/PlayfairDisplay[wght].ttf",
            "spacemono/SpaceMono-Regular.ttf",
        ),
    },
    "eval": {
        "display": (
            "righteous/Righteous-Regular.ttf",
            "shrikhand/Shrikhand-Regular.ttf",
            "dmserifdisplay/DMSerifDisplay-Regular.ttf",
        ),
        "body": ("poppins/Poppins-Regular.ttf", "fjallaone/FjallaOne-Regular.ttf", "caveat/Caveat[wght].ttf"),
    },
}

WORDS = {
    "train": {
        "adjectives": "Midnight Electric Golden Velvet Neon Wild Silent Crimson Lunar Rusty Paper Hollow Amber "
        "Broken Northern Secret Summer Winter Analog Cosmic",
        "nouns": "Echoes Garden Harbor Machine Riot Orchard Parade Lantern Tides Foxes Mirrors Circuit Meadow "
        "Signals Embers Comets Rivers Static Sparrows Atlas",
        "people": "Mara_Voss Theo_Lindqvist Ines_Carvalho Jonah_Pike Lena_Hartog Omar_Saidi Priya_Nair "
        "Felix_Brandt Nora_Quill Diego_Santoro Hana_Kobori Ruben_Achterberg",
        "venues": "Foundry Boathouse Observatory Granary Printworks Pavilion Cellar Conservatory Depot Playhouse",
        "streets": "Harbor Mill Station Cedar Foundry Market Linden Quarry Chapel Orchard Bridge Sailmaker",
        "cities": "Elmford Port_Haven Larkspur Westbrook Ashcombe Redwater Fernhill Kingsmere",
    },
    "eval": {
        "adjectives": "Glass Copper Distant Fever Marble Quiet Violet Feral Salt Iron Hazy Sudden",
        "nouns": "Lagoon Monarchs Compass Thicket Avalanche Satellites Kettle Willows Pilots Quartz",
        "people": "Sofia_Marek Kwame_Boateng Anouk_Delacroix Viktor_Hale Yara_Haddad Pim_Overbeek Celia_Roux",
        "venues": "Armoury Lighthouse Tannery Greenhouse Exchange Boilerhouse Gasworks",
        "streets": "Juniper Cooper Lantern Meridian Saddler Brewery Winslow",
        "cities": "Briar_Falls Oakhampton_Quay Silverden Marlow_Cross Thornby",
    },
}
EVENT_KINDS = (
    "Festival Night Jam Market Gala Fair Sessions Showcase Open_Air Quiz Workshop Comedy_Night "
    "Film_Club Book_Launch Food_Fest Dance_Party Exhibition Poetry_Slam Tour Marathon"
)
VENUE_KINDS = "Hall House Club Rooms Theatre Yard Bar Centre Loft Studios"
STREET_KINDS = "Street Road Avenue Lane Square Way"
CURRENCIES = {"EUR": "€", "USD": "$", "GBP": "£"}

# A notice is not an event, though it prints prices, days, times and addresses: its label holds the
# headline as the title and null everywhere else. ``slots`` are the table layout's row names; ``prices``
# and ``venues`` fill the places an event poster gives its price and venue.
NOTICES = {
    "train": {
        "rent": {
            "slots": ("AVAILABLE", "WHERE", "RENT"),
            "titles": ("Flat to Let", "Studio Available", "Room to Let", "Office Space to Rent", "Garage to Rent"),
            "amounts": (280, 1900),
            "prices": ("{money} per month", "{money}/month", "{money} pcm", "Rent {money} a week"),
            "dates": ("Available from {day}", "Move in {day}", "Free from {day}"),
            "times": ("Viewings {time} – {later}", "Call after {time}", "Open viewing {weekday} {time}"),
            "venues": ("{word} Court", "{word} House"),
            "extras": (
                "Deposit {money}",
                "Bills included",
                "No smoking",
                "Call {phone}",
                "Ask for {name}",
                "Furnished",
            ),
        },
        "hiring": {
            "slots": ("SHIFTS", "WHERE", "PAY"),
            "titles": ("We're Hiring", "Staff Wanted", "Join Our Team", "Baristas Wanted", "Help Wanted"),
            "amounts": (9, 29),
            "prices": ("{money} per hour", "{money}/hr", "Pay {money} an hour plus tips", "From {money} hourly"),
            "dates": ("Start {day}", "Apply by {day}", "Trial shifts from {day}"),
            "times": ("Shifts start {time}", "Morning shift {time} – {later}", "Interviews {weekday} {time}"),
            "venues": ("{word} Bakery", "{word} Diner"),
            "extras": (
                "Apply in person",
                "No experience needed",
                "Weekends and evenings",
                "Ask for {name}",
                "{phone}",
            ),
        },
        "prices": {
            "slots": ("HOURS", "FIND US", "PRICES"),
            "titles": ("Price List", "Our Prices", "Menu", "Services & Prices", "Café Menu"),
            "amounts": (2, 60),
            "items": "Coffee Tea Sandwich Soup Cake Haircut Beard_Trim Car_Wash Key_Cutting Bike_Service",
            "prices": ("{item} {money}", "{item} … {money}"),
            "dates": ("Prices from {day}", "New prices {day}"),
            "times": ("Open {time} – {later}", "Mon–Sat {time} – {later}", "Lunch served from {time}"),
            "venues": ("{word} Bakery", "{word} Barbers"),
            "extras": ("{item} {money}", "{item} {money}", "{item} {money}", "Cash and card", "Ask about gift cards"),
        },
    },
    "eval": {
        "rent": {
            "slots": ("FROM", "AT", "RENT"),
            "titles": ("Room Available", "To Let", "Desk Space for Hire", "Cabin Rental"),
            "amounts": (250, 2100),
            "prices": ("{money} each month", "Monthly rent: {money}", "{money} p.w."),
            "dates": ("Vacant from {day}", "Tenancy begins {day}"),
            "times": ("Visits between {time} and {later}", "Phone before {later}"),
            "venues": ("{word} Buildings",),
            "extras": ("One month deposit", "Utilities {money} extra", "Quiet tenants preferred", "Text {phone}"),
        },
        "hiring": {
            "slots": ("HOURS", "AT", "WAGE"),
            "titles": ("Job Vacancy", "Drivers Needed", "Position Open", "Now Recruiting"),
            "amounts": (8, 32),
            "prices": ("Wage: {money} an hour", "{money} per shift", "Earn {money} hourly"),
            "dates": ("Closing date {day}", "Training starts {day}"),
            "times": ("Clock on at {time}", "Hours {time} to {later}"),
            "venues": ("{word} Couriers", "{word} Kitchen"),
            "extras": ("Full or part time", "Bring two references", "Questions? {phone}", "Students welcome"),
        },
        "prices": {
            "slots": ("OPEN", "AT", "CHARGES"),
            "titles": ("Tariff", "Rate Card", "Today's Specials", "Our Charges"),
            "amounts": (2, 45),
            "items": "Espresso Bagel Smoothie Manicure Shoe_Repair Dry_Cleaning Photo_Prints Locker",
            "prices": ("{item} from {money}", "{item}: {money}"),
            "dates": ("Rates apply from {day}",),
            "times": ("Counter open {time} to {later}",),
            "venues": ("{word} Express", "{word} Kiosk"),
            "extras": ("{item}: {money}", "{item}: {money}", "No refunds", "Loyalty cards accepted"),
        },
        # The last two kinds have no counterpart in training.
        "sale": {
            "slots": ("COLLECT", "AT", "ASKING"),
            "titles": ("Bicycle for Sale", "Sofa for Sale", "Piano for Sale", "Canoe for Sale"),
            "amounts": (15, 600),
            "prices": ("{money} or nearest offer", "Asking {money}"),
            "dates": ("Collect before {day}",),
            "times": ("Ring after {time}",),
            "venues": ("{word} Flats",),
            "extras": ("Good condition", "Buyer collects", "Text {phone}", "Cash only"),
        },
        "lost": {
            "slots": ("LAST SEEN", "NEAR", "REWARD"),
            "titles": ("Lost Dog", "Missing Parrot", "Lost Keys", "Found: Tabby Cat"),
            "amounts": (10, 200),
            "prices": ("Reward {money}",),
            "dates": ("Last seen {day}", "Missing since {day}"),
            "times": ("Seen around {time}",),
            "venues": ("{word} Park",),
            "extras": ("Please call {phone}", "Answers to {name}", "Very friendly", "Check sheds and garages"),
        },
    },
}

# Features of real posters that build_varied and build_art draw; each split words them its own way.
# Only build_art draws a ``second_name``: a show or story named in large type under the title.
VARIATIONS = {
    "train": {
        "cents": ("{c}¢", "Admission {c}¢", "{c} cents", "Tickets {c}¢"),
        "ceiling": ("No seat over {c}¢", "No seat higher than {c}¢"),
        "season": ("Season {year}", "Spring {year}", "© {year}"),
        "corner": ("{a} and {b}", "{a} Ave. at {b} St."),
        "grounds": ("{venue}, {noun} Park", "{venue}, {noun} Gardens"),
        "joined": ("{venue}, {address}", "{venue} – {address}"),
        "subtitle": ("Live in Concert", "An Evening of {adjective} Music", "A Night of {noun}"),
        "stall": ("Cupcakes {money}", "Programme {money}", "Raffle tickets {money}"),
        "second_name": ("{a} and the {b}", "The {adjective} {a}", "{a} & {b}", "The Story of the {a}"),
    },
    "eval": {
        "cents": ("Only {c}¢", "{c}¢ a seat", "Seats {c} cents"),
        "ceiling": ("All seats under {c}¢", "Nothing above {c}¢"),
        "season": ("Summer season of {year}", "Series {year}"),
        "corner": ("{a} & {b}", "{a} Road at {b} Street"),
        "grounds": ("{venue}, {noun} Pier", "{venue}, {noun} Fields"),
        "joined": ("{venue} · {address}",),
        "subtitle": ("In Concert", "One Night Only", "An Afternoon of {noun}"),
        "stall": ("Hot dogs {money}", "T-shirts {money}"),
        "second_name": ("Tales of the {a}", "{adjective} {a} Returns", "{a} meets {b}"),
    },
}

# One row of every poster dataset, synthetic or real.
FEATURES = Features(
    {
        "images": List(Image()),
        "texts": List({"user": Value("string"), "assistant": Value("string")}),
        "layout": Value("string"),
        "photo": Value("bool"),
    }
)
LAYOUTS = {"train": ("centered", "bottom", "band", "table", "headline"), "eval": ("topbar", "card", "ticket")}
BACKGROUNDS = {"train": ("solid", "gradient", "circles", "stripes"), "eval": ("triangles", "grid", "waves")}
SIZES = ((768, 1024), (900, 900), (800, 1120))


class _SetArt(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        namespace.kind, namespace.build = "art", partial(build_art, values)


class _SetKind(argparse.Action):
    def __init__(self, option_strings, dest, const, **kwargs):
        super().__init__(option_strings, dest, nargs=0, const=const, **kwargs)

    def __call__(self, parser, namespace, values, option_string=None):
        namespace.kind, namespace.build = self.const


def _pick(rng, words):
    return rng.choice(words.split()).replace("_", " ")


def _title(rng, words):
    adjective, noun, person = (_pick(rng, words[k]) for k in ("adjectives", "nouns", "people"))
    kind = _pick(rng, EVENT_KINDS)
    return rng.choice(
        (
            f"{adjective} {noun}",
            f"{adjective} {noun} {kind}",
            f"The {noun} {kind}",
            f"{person} Live",
            f"{person}: {adjective} {noun}",
            f"{adjective} {kind}",
        )
    )


def _date(rng):
    """Return the label and the printed form of a date."""
    day = datetime.date(2027, 1, 1) + datetime.timedelta(days=rng.randrange(720))
    show_year = rng.random() < 0.7
    weekday, month = calendar.day_name[day.weekday()], calendar.month_name[day.month]
    year = f" {day.year}" if show_year else ""
    forms = [
        f"{weekday} {day.day} {month}{year}",
        f"{month} {day.day}{',' if show_year else ''}{year}",
        f"{weekday[:3]}, {month[:3]} {day.day}{year}",
        f"{day.day} {month[:3]}{year}",
        f"{day.day:02d}.{day.month:02d}.{day.year if show_year else ''}",
    ]
    last = day + datetime.timedelta(days=rng.randrange(1, 6))
    if last.month == day.month and rng.random() < 0.18:
        forms = [
            f"{day.day}–{last.day} {month}{year}",
            f"{month} {day.day} – {last.day}{',' if show_year else ''}{year}",
        ]
    label = day.isoformat() if show_year else f"{day.month:02d}-{day.day:02d}"
    return label, rng.choice(forms)


def _clock(rng, hour, minute):
    suffix = "AM" if hour < 12 else "PM"
    short = f"{(hour - 1) % 12 + 1}" + (f":{minute:02d}" if minute else "")
    return rng.choice((f"{hour:02d}:{minute:02d}", f"{short} {suffix}", f"{short}{suffix.lower()}"))


def _time(rng):
    hour, minute = rng.randrange(10, 23), rng.choice((0, 0, 0, 15, 30, 30, 45))
    start = _clock(rng, hour, minute)
    if rng.random() < 0.35:
        doors = _clock(rng, hour - 1, minute)
        printed = rng.choice(
            (f"Doors {doors} · Show {start}", f"Doors open {doors}, start {start}", f"Show {start} (doors {doors})")
        )
    else:
        printed = rng.choice((start, f"Starts {start}", f"From {start}", f"{start} till late"))
    return f"{hour:02d}:{minute:02d}", printed


def _money(rng, currency, amount):
    text = f"{amount:g}" if amount == int(amount) else f"{amount:.2f}"
    sign = CURRENCIES[currency]
    return rng.choice((f"{sign}{text}", f"{sign} {text}")) if currency != "EUR" else f"{text} {sign}"


def _price(rng):
    kind = rng.choices(("none", "free", "single", "several"), (0.12, 0.15, 0.4, 0.33))[0]
    if kind == "none":
        return None, None
    if kind == "free":
        return "free", rng.choice(("Free entry", "FREE", "Admission free", "Entry is free"))
    if rng.random() < 0.05:
        cents = sorted(rng.sample(range(10, 100, 5), 3))
        printed = rng.choice((f"{cents[0]}¢ · {cents[1]}¢ · {cents[2]}¢", f"Admission {cents[0]}¢ to {cents[2]}¢"))
        return f"{cents[0] / 100:g} USD", printed
    currency = rng.choice(tuple(CURRENCIES))
    door = rng.randrange(5, 46) + rng.choice((0, 0, 0, 0.5))
    money = partial(_money, rng, currency)
    label = f"{door:g} {currency}"
    if kind == "single":
        return label, rng.choice((f"Tickets {money(door)}", f"Entry: {money(door)}", money(door)))
    lower = max(2, math.floor(door * rng.uniform(0.5, 0.85)))
    if rng.random() < 0.2:
        printed = rng.choice((f"{money(lower)} – {money(door)}", f"Seats {money(lower)}, {money(door)}"))
        return f"{lower:g} {currency}", printed
    return label, rng.choice(
        (
            f"Presale {money(lower)} · Door {money(door)}",
            f"Door {money(door)} / Students {money(lower)}",
            f"{money(door)} at the door ({money(lower)} online)",
            f"Early bird {money(lower)}, at the door {money(door)}",
        )
    )


def _extras(rng, words):
    person, city = _pick(rng, words["people"]), _pick(rng, words["cities"])
    pool = (
        "18+",
        "All ages welcome",
        f"Presented by {person.split()[1]} Media",
        f"{rng.randrange(3, 25)}th annual edition",
        f"Supporting local artists since {rng.randrange(1975, 2020)}",
        f"Info: 555-01{rng.randrange(100):02d}",
        f"www.{_pick(rng, words['nouns']).lower()}.example",
        f"with special guest {person}",
        f"Supported by {city} Arts Council",
        f"Limited to {rng.randrange(8, 60) * 10} guests",
    )
    return rng.sample(pool, rng.randrange(0, 4))


def _traps(rng, split):
    """Return up to three lines that hold a time, date, price or address which answers no field."""
    words = WORDS[split]
    sign = rng.choice(tuple(CURRENCIES.values()))
    time, later = _clock(rng, rng.randrange(9, 13), 0), _clock(rng, rng.randrange(17, 24), rng.choice((0, 30)))
    day = f"{rng.randrange(1, 29)} {calendar.month_name[rng.randrange(1, 13)]}"
    cost = f"{sign}{rng.randrange(1, 6)}"
    street = f"{rng.randrange(1, 240)} {_pick(rng, words['streets'])} {_pick(rng, STREET_KINDS)}"
    pool = {
        "train": (
            f"Box office open {time} – {later}",
            f"Tickets on sale from {day}",
            f"Last entry {later}",
            f"Cloakroom {cost}",
            f"Drinks from {cost}",
            f"Tickets also sold at {_pick(rng, words['nouns'])} Records, {street}",
        ),
        "eval": (
            f"Curfew {later}",
            f"Early bird ends {day}",
            f"Parking {cost} per car",
            f"Next edition: {day}",
            f"Soundcheck {time}",
            f"Postal orders to {street}",
        ),
    }[split]
    return rng.sample(pool, rng.choice((0, 1, 1, 2, 3)))


def draw_event(rng, split):
    """Return the label of one event and the strings its poster prints."""
    words = WORDS[split]
    label, text = dict.fromkeys(FIELDS), dict.fromkeys(FIELDS)
    label["title"] = text["title"] = _title(rng, words)
    if rng.random() > 0.06:
        label["date"], text["date"] = _date(rng)
    if rng.random() > 0.08:
        label["start_time"], text["start_time"] = _time(rng)
    if rng.random() > 0.07:
        venue = rng.choice(
            (f"The {_pick(rng, words['venues'])}", f"{_pick(rng, words['venues'])} {_pick(rng, VENUE_KINDS)}")
        )
        label["venue"] = text["venue"] = venue
    if rng.random() > 0.25:
        street = f"{rng.randrange(1, 240)} {_pick(rng, words['streets'])} {_pick(rng, STREET_KINDS)}"
        label["address"] = text["address"] = f"{street}, {_pick(rng, words['cities'])}"
    label["price"], text["price"] = _price(rng)
    extras = _extras(rng, words) + _traps(rng, split)
    rng.shuffle(extras)
    # No layout holds more small print than this without shrinking the labelled lines too far.
    text["extras"] = extras[:4]
    text["subtitle"] = None
    if rng.random() < 0.25:
        person = _pick(rng, words["people"])
        forms = {
            "train": (f"A new comedy by {person}", f"{person.split()[1]} Productions presents"),
            "eval": (f"A play in three acts by {person}", f"Brought to you by {person}"),
        }
        text["subtitle"] = rng.choice(forms[split])
    return label, text


def _vary(rng, split, label, text):
    """Add features of real posters to one drawn event, changing its label where the instructions ask."""
    forms, words = VARIATIONS[split], WORDS[split]

    def say(key, **values):
        return rng.choice(forms[key]).format(**values)

    lines = []  # small print that answers no field
    price = rng.random()
    if price < 0.2:
        cents = rng.randrange(5, 100, 5)
        label["price"], text["price"] = f"{cents / 100:g} USD", say("cents", c=cents)
    elif price < 0.28:
        label["price"] = text["price"] = None
        lines.append(say("ceiling", c=rng.randrange(25, 100, 5)))
    if rng.random() < 0.15:
        label["date"] = text["date"] = None
        lines.append(say("season", year=rng.randrange(1934, 2029)))
    if label["address"] and rng.random() < 0.2:
        a, b = (street.replace("_", " ") for street in rng.sample(words["streets"].split(), 2))
        label["address"] = text["address"] = say("corner", a=a, b=b)
    if label["venue"]:
        place = rng.random()
        if place < 0.12:
            label["venue"] = text["venue"] = say("grounds", venue=label["venue"], noun=_pick(rng, words["nouns"]))
        elif place < 0.27 and label["address"]:
            text["venue"] = say("joined", venue=label["venue"], address=label["address"])
            text["address"] = None
        elif place < 0.4:
            text["venue_first"] = True
    named = any(person.replace("_", " ") in label["title"] for person in words["people"].split())
    if not named and rng.random() < 0.18:
        text["title"] = f"{_pick(rng, words['people'])}'s {label['title']}"
    if rng.random() < 0.15:
        text["subtitle"] = say("subtitle", adjective=_pick(rng, words["adjectives"]), noun=_pick(rng, words["nouns"]))
    if rng.random() < 0.1:
        lines.append(say("stall", money=_money(rng, rng.choice(tuple(CURRENCIES)), rng.randrange(1, 6))))
    text["extras"] = (lines + text["extras"])[:4]


def draw_notice(rng, split):
    """Return the kind of one notice that is not an event, its label and the strings it prints."""
    words = WORDS[split]
    kind = rng.choice(tuple(NOTICES[split]))
    notice = NOTICES[split][kind]
    currency = rng.choice(tuple(CURRENCIES))

    def fill(forms):
        day, month = rng.randrange(1, 29), rng.randrange(1, 13)
        name = calendar.month_name[month]
        return rng.choice(forms).format(
            money=_money(rng, currency, rng.randrange(*notice["amounts"])),
            item=_pick(rng, notice.get("items", "-")),
            day=rng.choice((f"{day} {name}", f"{name} {day}", f"{day:02d}.{month:02d}.")),
            weekday=rng.choice(calendar.day_name),
            time=_clock(rng, rng.randrange(6, 13), rng.choice((0, 0, 30))),
            later=_clock(rng, rng.randrange(14, 23), rng.choice((0, 0, 30))),
            phone=f"555-01{rng.randrange(100):02d}",
            name=_pick(rng, words["people"]),
            word=_pick(rng, words["venues"]),
        )

    label, text = dict.fromkeys(FIELDS), dict.fromkeys(FIELDS)
    label["title"] = text["title"] = rng.choice(notice["titles"])
    for field, key, chance in (("price", "prices", 0.95), ("date", "dates", 0.65), ("start_time", "times", 0.65)):
        if rng.random() < chance:
            text[field] = fill(notice[key])
    if rng.random() < 0.4:
        text["venue"] = fill(notice["venues"])
    if rng.random() < 0.6:
        street = f"{rng.randrange(1, 240)} {_pick(rng, words['streets'])} {_pick(rng, STREET_KINDS)}"
        text["address"] = f"{street}, {_pick(rng, words['cities'])}"
    text["extras"] = [fill((form,)) for form in rng.sample(notice["extras"], rng.randrange(1, 4))]
    text["subtitle"] = None
    text["slots"] = notice["slots"]
    return kind, label, text


def fetch_fonts(cache):
    """Download every font once into ``cache`` and return their local paths by split and role."""
    cache.mkdir(parents=True, exist_ok=True)
    paths = {}
    for split, roles in FONTS.items():
        paths[split] = {}
        for role, names in roles.items():
            paths[split][role] = []
            for name in names:
                target = cache / name.split("/")[1]
                if not target.exists():
                    url = (
                        f"https://raw.githubusercontent.com/google/fonts/{FONTS_COMMIT}/ofl/{urllib.parse.quote(name)}"
                    )
                    with urllib.request.urlopen(url, timeout=60) as response:
                        partial = target.with_suffix(".part")
                        partial.write_bytes(response.read())
                    partial.replace(target)
                paths[split][role].append(str(target))
    return paths


def _luminance(color):
    return sum(w * c for w, c in zip((0.2126, 0.7152, 0.0722), color, strict=True)) / 255


def _palette(rng):
    """Return background, shade, text and accent colors with readable contrast."""
    dark = rng.random() < 0.5
    base = tuple(rng.randrange(5, 70) if dark else rng.randrange(185, 252) for _ in range(3))
    shade = tuple(min(255, max(0, c + (22 if dark else -22))) for c in base)
    ink = tuple(rng.randrange(228, 256) if dark else rng.randrange(0, 45) for _ in range(3))
    while True:
        accent = tuple(rng.randrange(256) for _ in range(3))
        if abs(_luminance(accent) - _luminance(base)) > 0.5:
            return base, shade, ink, accent


def _background(rng, style, size, base, shade):
    width, height = size
    image = PILImage.new("RGB", size, base)
    draw = ImageDraw.Draw(image)
    if style == "gradient":
        for y in range(height):
            mix = y / height
            draw.line(
                [(0, y), (width, y)], fill=tuple(int(a + (b - a) * mix) for a, b in zip(base, shade, strict=True))
            )
    elif style == "circles":
        for _ in range(rng.randrange(4, 12)):
            x, y, r = rng.randrange(width), rng.randrange(height), rng.randrange(40, 260)
            draw.ellipse([x - r, y - r, x + r, y + r], fill=shade if rng.random() < 0.6 else None, outline=shade)
    elif style == "stripes":
        step = rng.randrange(40, 110)
        for x in range(-height, width, step * 2):
            draw.polygon([(x, 0), (x + step, 0), (x + step + height, height), (x + height, height)], fill=shade)
    elif style == "triangles":
        for _ in range(rng.randrange(8, 25)):
            x, y, r = rng.randrange(width), rng.randrange(height), rng.randrange(30, 190)
            draw.polygon([(x, y - r), (x - r, y + r), (x + r, y + r)], fill=shade)
    elif style == "grid":
        step = rng.randrange(30, 80)
        for x in range(0, width, step):
            draw.line([(x, 0), (x, height)], fill=shade, width=3)
        for y in range(0, height, step):
            draw.line([(0, y), (width, y)], fill=shade, width=3)
    elif style == "waves":
        gap, amplitude = rng.randrange(35, 80), rng.randrange(8, 30)
        for y in range(0, height, gap):
            points = [(x, y + amplitude * math.sin(x / 45)) for x in range(0, width + 8, 8)]
            draw.line(points, fill=shade, width=rng.randrange(3, 10))
    return image


def _wrap(font, text, width):
    lines = []
    for word in text.split():
        if lines and font.getlength(f"{lines[-1]} {word}") <= width:
            lines[-1] = f"{lines[-1]} {word}"
        else:
            lines.append(word)
    return lines


def _stack(draw, blocks, box, align="center", valign="center"):
    """Draw ``(text, font_path, size, color)`` blocks in ``box``, shrinking all of them until they fit."""
    left, top, right, bottom = box
    width, scale = right - left, 1.0
    while True:
        laid, total = [], 0
        for text, path, size, color in blocks:
            font = ImageFont.truetype(path, max(12, int(size * scale)))
            lines = _wrap(font, text, width)
            line_height = int(font.size * 1.25)
            laid.append((lines, font, color, line_height))
            total += line_height * len(lines) + int(font.size * 0.45)
        widest = max((font.getlength(line) for lines, font, _, _ in laid for line in lines), default=0)
        if total <= bottom - top and widest <= width:
            break
        scale *= 0.93
        if scale < 0.25:
            raise ValueError(f"poster text does not fit its box: {[b[0] for b in blocks]}")
    y = top + {"top": 0, "center": (bottom - top - total) // 2, "bottom": bottom - top - total}[valign]
    for lines, font, color, line_height in laid:
        for line in lines:
            length = font.getlength(line)
            x = left + {"left": 0, "center": (width - length) / 2, "right": width - length}[align]
            draw.text((x, y), line, font=font, fill=color)
            y += line_height
        y += int(font.size * 0.45)


def _over_art(rng, art, lettering, base):
    """Return ``lettering`` on the picture ``art``, the picture faded and the letters haloed in ``base``."""
    picture = ImageOps.fit(art, lettering.size)
    picture = PILImage.blend(picture, PILImage.new("RGB", lettering.size, base), rng.uniform(0.1, 0.5))
    halo = lettering.getchannel("A").filter(ImageFilter.MaxFilter(rng.choice((3, 5, 7))))
    picture.paste(base, mask=halo.filter(ImageFilter.GaussianBlur(rng.uniform(1, 5))))
    picture.paste(lettering, mask=lettering)
    return picture


def render_poster(rng, split, text, fonts, art=None):
    """Return the flat poster image for the printed strings ``text`` and the layout it used.

    With ``art`` the poster is lettered over that picture instead of a drawn background.
    """
    size = rng.choice(SIZES)
    width, height = size
    base, shade, ink, accent = _palette(rng)
    if art is None:
        image = _background(rng, rng.choice(BACKGROUNDS[split]), size, base, shade)
    else:  # lettering only, clear but already tinted so that its soft edges blend with the halo
        image = PILImage.new("RGBA", size, (*base, 0))
    draw = ImageDraw.Draw(image)
    display = rng.choice(fonts[split]["display"])
    body, second = rng.choice(fonts[split]["body"]), rng.choice(fonts[split]["body"])
    shout = rng.random() < 0.4
    title = text["title"].upper() if shout else text["title"]
    margin = width // 14

    def block(value, scale, color=ink, path=body):
        return [(value, path, int(width * scale), color)] if value else []

    heading = block(title, rng.uniform(0.105, 0.16), accent, display)
    if "subtitle_scale" in text:  # a second name, always smaller than the title
        heading += block(text["subtitle"], text["subtitle_scale"], ink, display)
    else:
        heading += block(text["subtitle"], 0.032, ink, second)
    when = block(text["date"], 0.055) + block(text["start_time"], 0.045)
    where = block(text["venue"], 0.052, ink, second) + block(text["address"], 0.032, ink, second)
    cost = block(text["price"], 0.045, accent)
    extras = [item for extra in text["extras"] for item in block(extra, 0.028, ink, second)]
    if text.get("venue_first"):  # the place in the biggest type, the show's name under it
        venue = text["venue"].upper() if shout else text["venue"]
        heading = [(venue, display, heading[0][2], accent), (title, display, int(width * 0.065), ink), *heading[1:]]
        where = where[1:]
    info = when + where + cost
    layout = rng.choice(LAYOUTS[split])
    inner = (margin, margin, width - margin, height - margin)

    if layout == "centered":
        _stack(draw, heading + info + extras, inner)
    elif layout == "bottom":
        _stack(draw, heading, (margin, margin, width - margin, int(height * 0.45)), "left", "top")
        _stack(draw, info + extras, (margin, int(height * 0.5), width - margin, height - margin), "left", "bottom")
    elif layout == "band":
        split_at = int(height * rng.uniform(0.42, 0.55))
        draw.rectangle([0, split_at, width, height], fill=ink)
        _stack(draw, heading + extras[:1], (margin, margin, width - margin, split_at - margin // 2))
        lower = [(value, path, scaled, base) for value, path, scaled, _ in info + extras[1:]]
        if lower:
            _stack(draw, lower, (margin, split_at + margin // 2, width - margin, height - margin // 2))
    elif layout == "table":
        _stack(draw, heading, (margin, margin, width - margin, int(height * 0.34)), "left")
        slots = text.get("slots", ("WHEN", "WHERE", "TICKETS"))
        rows = [(name, items) for name, items in zip(slots, (when, where, cost), strict=True) if items]
        top, row_height = int(height * 0.38), int(height * 0.5) // max(1, len(rows))
        for name, items in rows:
            draw.line([(margin, top), (width - margin, top)], fill=accent, width=3)
            _stack(draw, block(name, 0.03, accent), (margin, top + 8, width // 3, top + row_height - 8), "left", "top")
            _stack(draw, items, (width // 3, top + 8, width - margin, top + row_height - 8), "left", "top")
            top += row_height
        if extras:
            _stack(draw, extras[:2], (margin, int(height * 0.89), width - margin, height - 10))
    elif layout == "headline":
        if when:
            _stack(draw, when, (margin, margin, width - margin, int(height * 0.24)), "right", "top")
        _stack(draw, heading, (margin, int(height * 0.26), width - margin, int(height * 0.64)), "left")
        rest = where + cost + extras
        if rest:
            _stack(draw, rest, (margin, int(height * 0.68), width - margin, height - margin), "left", "bottom")
    elif layout == "topbar":
        bar = int(height * 0.2)
        draw.rectangle([0, 0, width, bar], fill=ink)
        top_items = [(value, path, scaled, base) for value, path, scaled, _ in when]
        if top_items:
            _stack(draw, top_items, (margin, 10, width - margin, bar - 10))
        _stack(draw, heading, (margin, bar + margin, width - margin, int(height * 0.66)), "center")
        rest = where + cost + extras
        if rest:
            _stack(draw, rest, (margin, int(height * 0.68), width - margin, height - margin))
    elif layout == "card":
        card = (margin, int(height * 0.12), width - margin, int(height * 0.88))
        draw.rounded_rectangle(card, radius=30, fill=base, outline=accent, width=6)
        pad = margin // 2 + 10
        _stack(draw, heading + info, (card[0] + pad, card[1] + pad, card[2] - pad, card[3] - pad))
        if extras:
            _stack(draw, extras[:2], (margin, card[3] + 8, width - margin, height - 8))
    else:
        tear = int(height * 0.68)
        draw.rectangle([margin // 2, margin // 2, width - margin // 2, height - margin // 2], outline=ink, width=4)
        for x in range(margin // 2, width - margin // 2, 28):
            draw.line([(x, tear), (x + 14, tear)], fill=ink, width=4)
        _stack(draw, heading + when + extras, (margin, margin, width - margin, tear - 20), "left")
        stub = where + cost
        if stub:
            _stack(draw, stub, (margin, tear + 20, width - margin, height - margin), "left")
    if art is not None:
        image = _over_art(rng, art, image, base)
    return image, layout


def _perspective(source, target):
    """Coefficients mapping each ``target`` corner back to its ``source`` corner, as PIL expects."""
    rows, values = [], []
    for (x, y), (u, v) in zip(target, source, strict=True):
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        rows.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        values += [u, v]
    return np.linalg.solve(np.array(rows, float), np.array(values, float)).tolist()


def photograph(rng, poster):
    """Return ``poster`` as a phone photo of it on a wall: tilt, perspective, uneven light, blur, noise."""
    width, height = poster.size
    pad_x, pad_y = int(width * 0.14), int(height * 0.12)
    canvas = (width + 2 * pad_x, height + 2 * pad_y)
    corners = [(pad_x, pad_y), (pad_x + width, pad_y), (pad_x + width, pad_y + height), (pad_x, pad_y + height)]
    angle = math.radians(rng.uniform(-7, 7))
    cx, cy = canvas[0] / 2, canvas[1] / 2
    moved = []
    for x, y in corners:
        dx, dy = x - cx, y - cy
        moved.append(
            (
                cx + dx * math.cos(angle) - dy * math.sin(angle) + rng.uniform(-0.05, 0.05) * width,
                cy + dx * math.sin(angle) + dy * math.cos(angle) + rng.uniform(-0.04, 0.04) * height,
            )
        )
    # Keep every corner inside the frame, so no labelled text leaves the picture.
    moved = [(min(max(x, 4), canvas[0] - 4), min(max(y, 4), canvas[1] - 4)) for x, y in moved]
    coefficients = _perspective([(0, 0), (width, 0), (width, height), (0, height)], moved)
    warped = poster.convert("RGBA").transform(
        canvas, PILImage.Transform.PERSPECTIVE, coefficients, PILImage.Resampling.BICUBIC
    )
    noise = np.random.default_rng(rng.randrange(2**32))
    wall_color = np.array([rng.randrange(40, 220) for _ in range(3)], float)
    wall = np.clip(wall_color + noise.normal(0, 9, (canvas[1], canvas[0], 3)), 0, 255).astype(np.uint8)
    scene = PILImage.fromarray(wall).filter(ImageFilter.GaussianBlur(1))
    scene.paste(warped, (0, 0), warped)
    pixels = np.asarray(scene, dtype=float)
    yy, xx = np.mgrid[0 : canvas[1], 0 : canvas[0]]
    direction = rng.uniform(0, 2 * math.pi)
    ramp = (xx / canvas[0] - 0.5) * math.cos(direction) + (yy / canvas[1] - 0.5) * math.sin(direction)
    pixels *= rng.uniform(0.7, 1.1) * (1 + ramp * rng.uniform(0, 0.5))[..., None]
    pixels += noise.normal(0, rng.uniform(0, 7), pixels.shape)
    if rng.random() < 0.3:  # glare from a lamp or the sun
        gx, gy = rng.uniform(0.2, 0.8) * canvas[0], rng.uniform(0.2, 0.8) * canvas[1]
        glare = np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2 * (rng.uniform(0.1, 0.25) * canvas[0]) ** 2))
        pixels += (255 - pixels) * (rng.uniform(0.3, 0.6) * glare)[..., None]
    if rng.random() < 0.3:  # the shadow of whoever holds the phone
        across = xx * math.cos(direction) + yy * math.sin(direction)
        edge = np.quantile(across, rng.uniform(0.3, 0.7))
        pixels *= (1 - rng.uniform(0.25, 0.5) / (1 + np.exp((across - edge) / 12)))[..., None]
    result = PILImage.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))
    result = result.filter(ImageFilter.GaussianBlur(rng.uniform(0, 1.1)))
    if rng.random() < 0.3:  # a small or distant shot
        shrink = rng.uniform(0.65, 0.85)
        small = result.resize((int(canvas[0] * shrink), int(canvas[1] * shrink)), PILImage.Resampling.BILINEAR)
        result = small.resize(canvas, PILImage.Resampling.BILINEAR)
    return result


def _row(rng, split, label, text, fonts, art=None):
    image, layout = render_poster(rng, split, text, fonts, art)
    photo = rng.random() < 0.6
    if photo:
        image = photograph(rng, image)
    image.thumbnail((1280, 1280))
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=rng.randrange(55, 93))
    return {
        "images": [{"bytes": buffer.getvalue(), "path": None}],
        "texts": [{"user": PROMPT, "assistant": json.dumps(label, ensure_ascii=False)}],
        "layout": layout,
        "photo": photo,
    }


def make_example(split, seed, index, fonts):
    """Return one event poster row; the same arguments always give the same row."""
    rng = random.Random(f"{split}:{seed}:{index}")
    label, text = draw_event(rng, split)
    return _row(rng, split, label, text, fonts)


def build_varied(split, seed, index, fonts):
    """Return one event row with features of real posters; the same arguments give the same row."""
    rng = random.Random(f"varied:{split}:{seed}:{index}")
    label, text = draw_event(rng, split)
    _vary(rng, split, label, text)
    return _row(rng, split, label, text, fonts)


def build_notice(split, seed, index, fonts):
    """Return one non-event row, with its kind in ``layout``; the same arguments give the same row."""
    rng = random.Random(f"notice:{split}:{seed}:{index}")
    kind, label, text = draw_notice(rng, split)
    row = _row(rng, split, label, text, fonts)
    row["layout"] = f"notice-{kind}"
    return row


@lru_cache
def _pictures(folder):
    paths = sorted(folder.glob("*.jpg"))
    if not paths:
        raise FileNotFoundError(f"no artwork in {folder}: fill it with backgrounds.py")
    return paths


def build_art(backgrounds, split, seed, index, fonts):
    """Return one row lettered over artwork from ``backgrounds``, one in ten of them a notice.

    The same arguments and the same artwork give the same row.
    """
    rng = random.Random(f"art:{split}:{seed}:{index}")
    kind = None
    if rng.random() < 0.1:
        kind, label, text = draw_notice(rng, split)
    else:
        label, text = draw_event(rng, split)
        _vary(rng, split, label, text)
        # Under a venue set in the biggest type, a large second name would outrank the title.
        if not text.get("venue_first") and rng.random() < 0.25:
            words = WORDS[split]
            a, b, adjective = (_pick(rng, words[key]) for key in ("nouns", "nouns", "adjectives"))
            text["subtitle"] = rng.choice(VARIATIONS[split]["second_name"]).format(a=a, b=b, adjective=adjective)
            text["subtitle_scale"] = rng.uniform(0.06, 0.085)
    with PILImage.open(rng.choice(_pictures(backgrounds / split))) as picture:
        art = picture.convert("RGB")
    row = _row(rng, split, label, text, fonts, art)
    if kind:
        row["layout"] = f"notice-{kind}"
    return row


def add_kind_options(parser):
    """Add the options that pick what is drawn, as ``build`` (the row builder) and ``kind`` (its name)."""
    parser.set_defaults(build=make_example, kind="posters")
    group = parser.add_mutually_exclusive_group()
    for kind, build, text in (
        ("notices", build_notice, "notices that are not events"),
        ("varied", build_varied, "posters with features of real ones"),
    ):
        group.add_argument(f"--{kind}", action=_SetKind, const=(kind, build), help=f"draw {text}")
    group.add_argument("--art", metavar="DIR", type=Path, action=_SetArt, help="letter over backgrounds.py artwork")


def _build_from_args(task):
    build, *arguments = task
    return build(*arguments)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=tuple(LAYOUTS), required=True)
    parser.add_argument("--n", type=int, required=True)
    add_kind_options(parser)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--font-cache", type=Path, default=Path.home() / ".cache" / "event_posters" / "fonts")
    parser.add_argument("--out", type=Path, help="write a parquet file to this path")
    parser.add_argument("--preview", type=Path, help="write each poster and its label to this directory")
    parser.add_argument("--push-to-hub", help="upload to this HuggingFace dataset repository, kept private")
    args = parser.parse_args()
    if not (args.out or args.preview or args.push_to_hub):
        parser.error("give at least one of --out, --preview or --push-to-hub")

    fonts = fetch_fonts(args.font_cache)
    tasks = [(args.build, args.split, args.seed, index, fonts) for index in range(args.n)]
    with Pool(args.workers) as pool:
        rows = pool.map(_build_from_args, tasks, chunksize=8)

    if args.preview:
        args.preview.mkdir(parents=True, exist_ok=True)
        for index, row in enumerate(rows):
            (args.preview / f"{index:04d}.jpg").write_bytes(row["images"][0]["bytes"])
            (args.preview / f"{index:04d}.json").write_text(row["texts"][0]["assistant"], encoding="utf-8")
    if args.out or args.push_to_hub:
        dataset = Dataset.from_list(rows, features=FEATURES)
        if args.out:
            dataset.to_parquet(args.out)
        if args.push_to_hub:
            dataset.push_to_hub(args.push_to_hub, split="train" if args.split == "train" else "test", private=True)
    print(f"made {len(rows)} {args.split} {args.kind} with seed {args.seed}")


if __name__ == "__main__":
    main()
