"""Shelf-life defaults and freshness math.

These are conservative refrigerator estimates for a typical home kitchen.
They are defaults, not food-safety advice: the user can edit any item's
expiry in the app.
"""
from __future__ import annotations

DAY = 86400

# Produce (fridge). Keys are lower-case class names, as emitted by YOLO.
PRODUCE_DAYS: dict[str, int] = {
    "apple": 30, "banana": 5, "orange": 21, "lemon": 21, "lime": 21,
    "broccoli": 5, "carrot": 21, "tomato": 10, "cucumber": 7, "bell pepper": 10,
    "pepper": 10, "lettuce": 7, "spinach": 5, "onion": 30, "potato": 30,
    "avocado": 4, "strawberry": 4, "grapes": 7, "pear": 14, "zucchini": 7,
    "eggplant": 7, "cabbage": 21, "cauliflower": 7, "mushroom": 5, "garlic": 60,
    "kiwi": 14, "mango": 5, "peach": 4, "watermelon": 7,
}

# Packaged goods: matched against OpenFoodFacts `categories_tags` (en:...).
# First match wins, so more specific patterns come first.
CATEGORY_RULES: list[tuple[str, str, int]] = [
    # (substring in tag, display category, days)
    ("fresh-meats", "meat", 3), ("poultry", "meat", 3), ("fish", "fish", 2),
    ("seafood", "fish", 2), ("meats", "meat", 4),
    ("milks", "dairy", 7), ("yogurts", "dairy", 14), ("cheeses", "dairy", 21),
    ("creams", "dairy", 7), ("butters", "dairy", 30), ("eggs", "eggs", 21),
    ("dairies", "dairy", 10),
    ("breads", "bakery", 5), ("pastries", "bakery", 3),
    ("fresh-vegetables", "produce", 7), ("fresh-fruits", "produce", 7),
    ("juices", "drinks", 7), ("beverages", "drinks", 180),
    ("sauces", "condiments", 90), ("condiments", "condiments", 180),
    ("frozen", "frozen", 90),
    ("canned", "pantry", 365), ("pastas", "pantry", 365), ("rices", "pantry", 365),
    ("cereals", "pantry", 180), ("snacks", "snacks", 90), ("chocolates", "snacks", 180),
]
DEFAULT_PACKAGED_DAYS = 14
DEFAULT_PRODUCE_DAYS = 7

EMOJI = {
    "apple": "🍎", "banana": "🍌", "orange": "🍊", "lemon": "🍋", "broccoli": "🥦",
    "carrot": "🥕", "tomato": "🍅", "cucumber": "🥒", "pepper": "🫑", "bell pepper": "🫑",
    "lettuce": "🥬", "onion": "🧅", "potato": "🥔", "avocado": "🥑", "strawberry": "🍓",
    "grapes": "🍇", "pear": "🍐", "eggplant": "🍆", "mushroom": "🍄", "garlic": "🧄",
    "kiwi": "🥝", "mango": "🥭", "peach": "🍑", "watermelon": "🍉",
    "spinach": "🥬", "cabbage": "🥬", "zucchini": "🥒", "cauliflower": "🥦", "corn": "🌽",
    "milk": "🥛", "yogurt": "🥛", "cheese": "🧀", "butter": "🧈", "egg": "🥚", "eggs": "🥚",
    "chicken": "🍗", "beef": "🥩", "steak": "🥩", "salmon": "🐟", "bread": "🍞", "pita": "🫓",
    "hummus": "🫘", "tofu": "🧈", "juice": "🧃", "rice": "🍚", "pasta": "🍝",
    "dairy": "🥛", "meat": "🥩", "fish": "🐟", "bakery": "🍞",
    "drinks": "🧃", "frozen": "🧊", "pantry": "🥫", "snacks": "🍫", "condiments": "🫙",
    "produce": "🥬", "unknown": "❔",
}


def emoji_for(name: str, category: str | None = None, source: str | None = None) -> str:
    """Best emoji placeholder for items without a photo: whole name, then any word, then category."""
    if source == "unknown":
        return EMOJI["unknown"]
    key = name.lower().strip()
    if key in EMOJI:
        return EMOJI[key]
    for word in sorted(key.replace("-", " ").split(), key=len, reverse=True):
        for cand in (word, word.rstrip("s"), word[:-2] if word.endswith("es") else word):
            if cand in EMOJI:
                return EMOJI[cand]
    return EMOJI.get(category or "", "🛒")


def produce_days(label: str) -> int:
    return PRODUCE_DAYS.get(label.lower().strip(), DEFAULT_PRODUCE_DAYS)


def classify_packaged(categories_tags: list[str] | None) -> tuple[str | None, int]:
    """Map OpenFoodFacts category tags to (category, shelf-life days)."""
    # OFF lists tags general → specific ("en:dairies", "en:yogurts"), so iterate
    # the rules (ordered specific → general) on the outside: the most specific rule wins.
    tags = [t.lower() for t in categories_tags or []]
    for needle, category, days in CATEGORY_RULES:
        if any(needle in t for t in tags):
            return category, days
    return None, DEFAULT_PACKAGED_DAYS


def freshness(added_at: int, expires_at: int | None, now: int) -> float | None:
    """Remaining shelf life as a fraction: 1.0 = just bought, 0.0 = expired."""
    if not expires_at:
        return None
    total = max(expires_at - added_at, 1)
    return max(0.0, min(1.0, (expires_at - now) / total))


def days_left(expires_at: int | None, now: int) -> float | None:
    if not expires_at:
        return None
    return round((expires_at - now) / DAY, 1)


def urgency_level(fresh: float | None, days: float | None) -> str:
    """green / yellow / red bucket (the UI renders a continuous hue)."""
    if fresh is None:
        return "green"
    if fresh <= 0.2 or (days is not None and days <= 1.5):
        return "red"
    if fresh <= 0.5:
        return "yellow"
    return "green"
