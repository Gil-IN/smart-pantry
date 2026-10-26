"""GenAI "Chef": turn the most urgent items into 2-3 short recipes.

The LLM is treated as an untrusted component:
* it gets item IDs, not just names, and must say which IDs a recipe uses;
* the response must be JSON and is validated field by field;
* IDs it invents are dropped, recipes using no real item are dropped;
* a malformed answer is retried once, then surfaced as a clean error.
That validation is what makes "I cooked this" safe to wire to the database.

Providers: gemini | openai | mock (offline, deterministic, used in tests/demos).
"""
from __future__ import annotations

import json
import logging
import random
import re

import requests

from .. import db
from ..shelf_life import days_left

log = logging.getLogger(__name__)

SYSTEM = (
    "You are a practical home chef who helps people avoid food waste. "
    "You write short, realistic weeknight recipes using what is in the fridge. "
    "Always answer with valid JSON only, no markdown."
)

SCHEMA_HINT = """Return JSON exactly in this shape:
{
  "recipes": [
    {
      "title": "string, max 60 chars",
      "minutes": integer total time,
      "servings": integer,
      "uses_item_ids": [integer ids from the URGENT list that this recipe uses],
      "uses_staples": ["staple names used"],
      "ingredients": ["short ingredient lines with amounts"],
      "steps": ["3 to 6 short steps"],
      "why": "one sentence on which expiring items it saves"
    }
  ]
}"""


class RecipeError(RuntimeError):
    pass


# --------------------------------------------------------------------------- inputs

def pick_ingredients(conn, n_urgent: int = 3, n_staples: int = 5, seed: int | None = None):
    now = db.now()
    items = [i for i in db.list_items(conn, "active") if i["source"] != "unknown"][:n_urgent]
    for i in items:
        i["days_left"] = days_left(i["expires_at"], now)
    staples = [s["name"] for s in db.list_staples(conn)]
    rng = random.Random(seed)
    if len(staples) > n_staples:
        staples = rng.sample(staples, n_staples)
    return items, staples


def build_prompt(items: list[dict], staples: list[str], n_recipes: int = 3) -> str:
    def describe(i: dict) -> str:
        d = i.get("days_left")
        when = "no expiry set" if d is None else ("expired" if d <= 0 else f"{d:g} days left")
        return f'- id {i["id"]}: {i["name"]} (qty {i["quantity"]}, {when})'

    urgent = "\n".join(describe(i) for i in items)
    return (
        f"URGENT items (use as many as possible, most urgent first):\n{urgent}\n\n"
        f"Pantry staples available: {', '.join(staples)}\n\n"
        f"Suggest {n_recipes} different recipes, each under 40 minutes. "
        f"Each recipe must use at least one URGENT item. Do not assume other ingredients "
        f"beyond the lists, except water and common spices.\n\n{SCHEMA_HINT}"
    )


# --------------------------------------------------------------------------- validation

def _extract_json(text: str) -> dict:
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < 0:
        raise ValueError("no JSON object in response")
    return json.loads(text[start:end + 1])


def validate(data: dict, valid_ids: set[int], max_recipes: int = 3) -> list[dict]:
    recipes = data.get("recipes") if isinstance(data, dict) else None
    if not isinstance(recipes, list):
        raise ValueError("missing 'recipes' list")
    out = []
    for r in recipes:
        if not isinstance(r, dict) or not isinstance(r.get("title"), str):
            continue
        ids = []
        for v in r.get("uses_item_ids") or []:
            try:
                v = int(v)
            except (TypeError, ValueError):
                continue
            if v in valid_ids and v not in ids:
                ids.append(v)
        if not ids:
            continue
        steps = [str(s).strip() for s in (r.get("steps") or []) if str(s).strip()][:8]
        if not steps:
            continue
        def _int(x, d):
            try:
                return max(1, int(x))
            except (TypeError, ValueError):
                return d
        out.append({
            "title": r["title"].strip()[:80],
            "minutes": _int(r.get("minutes"), 30),
            "servings": _int(r.get("servings"), 2),
            "uses_item_ids": ids,
            "uses_staples": [str(s) for s in (r.get("uses_staples") or [])][:10],
            "ingredients": [str(s) for s in (r.get("ingredients") or [])][:15],
            "steps": steps,
            "why": str(r.get("why") or "")[:200],
        })
        if len(out) >= max_recipes:
            break
    if not out:
        raise ValueError("no usable recipes in response")
    return out


# --------------------------------------------------------------------------- providers

def _gemini(cfg, prompt: str) -> str:
    if not cfg.gemini_api_key:
        raise RecipeError("GEMINI_API_KEY is not set")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{cfg.gemini_model}:generateContent"
    body = {
        "systemInstruction": {"parts": [{"text": SYSTEM}]},
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.8},
    }
    r = requests.post(url, json=body, headers={"x-goog-api-key": cfg.gemini_api_key}, timeout=45)
    if r.status_code != 200:
        raise RecipeError(f"Gemini API error {r.status_code}: {r.text[:200]}")
    try:
        return r.json()["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError, ValueError) as exc:
        raise RecipeError(f"unexpected Gemini response: {exc}") from exc


def _openai(cfg, prompt: str) -> str:
    if not cfg.openai_api_key:
        raise RecipeError("OPENAI_API_KEY is not set")
    body = {
        "model": cfg.openai_model,
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
        "response_format": {"type": "json_object"},
    }
    r = requests.post("https://api.openai.com/v1/chat/completions", json=body, timeout=60,
                      headers={"Authorization": f"Bearer {cfg.openai_api_key}"})
    if r.status_code != 200:
        raise RecipeError(f"OpenAI API error {r.status_code}: {r.text[:200]}")
    try:
        return r.json()["choices"][0]["message"]["content"]
    except (KeyError, IndexError, ValueError) as exc:
        raise RecipeError(f"unexpected OpenAI response: {exc}") from exc


def _mock(items: list[dict], staples: list[str]) -> str:
    """Offline template chef — keeps the demo working with no API key or no Wi-Fi."""
    names = [i["name"].lower() for i in items]
    lower = [x.lower() for x in staples]
    fat = next((x for x in lower if "oil" in x or "butter" in x), "olive oil")
    season = next((x for x in lower if x in ("salt", "black pepper", "pepper")), "salt")
    extra = next((x for x in lower if x not in (fat, season)), "garlic")
    s = [fat, season, extra]
    templates = [
        ("{a} & {b} skillet", 20, ["Chop the {a} and the {b}.", "Sauté in {s0} over medium heat for 8 minutes.",
                                    "Season with {s1} and serve warm."]),
        ("Roasted {a} with {s2}", 35, ["Heat the oven to 220°C.", "Toss the {a} with {s0} and {s2}.",
                                       "Roast for 25 minutes until golden."]),
        ("{a} frittata", 25, ["Whisk eggs with a pinch of {s1}.", "Cook the {a} for 5 minutes, pour the eggs over.",
                              "Cover and cook on low for 10 minutes."]),
    ]
    recipes = []
    for k, (title, minutes, steps) in enumerate(templates):
        a = items[k % len(items)]
        b = items[(k + 1) % len(items)]
        fmt = {"a": a["name"].lower(), "b": b["name"].lower(), "s0": s[0], "s1": s[1 % len(s)], "s2": s[2 % len(s)]}
        ids = sorted({a["id"], b["id"]}) if "{b}" in title else [a["id"]]
        recipes.append({
            "title": title.format(**fmt).capitalize(),
            "minutes": minutes, "servings": 2,
            "uses_item_ids": ids,
            "uses_staples": [fmt["s0"], fmt["s1"]],
            "ingredients": [n for n in names if n in (fmt["a"], fmt["b"])] + [fmt["s0"], fmt["s1"]],
            "steps": [st.format(**fmt) for st in steps],
            "why": f"Uses up the {fmt['a']} before it goes off.",
        })
    return json.dumps({"recipes": recipes})


# --------------------------------------------------------------------------- entry point

def generate(cfg, conn, seed: int | None = None) -> dict:
    items, staples = pick_ingredients(conn, cfg.recipe_urgent_items, cfg.recipe_staples, seed)
    if not items:
        raise RecipeError("No items in the fridge yet — scan something first.")
    valid_ids = {i["id"] for i in items}
    prompt = build_prompt(items, staples)
    provider = cfg.llm_provider.lower()

    last_err: Exception | None = None
    for attempt in range(2):
        if provider == "gemini":
            raw = _gemini(cfg, prompt)
        elif provider == "openai":
            raw = _openai(cfg, prompt)
        elif provider == "mock":
            raw = _mock(items, staples)
        else:
            raise RecipeError(f"unknown LLM_PROVIDER '{cfg.llm_provider}'")
        try:
            recipes = validate(_extract_json(raw), valid_ids)
            break
        except ValueError as exc:
            last_err = exc
            log.warning("LLM answer rejected (attempt %d): %s", attempt + 1, exc)
            prompt += "\n\nYour previous answer was invalid. Reply with JSON only, matching the shape exactly."
    else:
        raise RecipeError(f"The AI returned an invalid answer twice ({last_err}).")

    return {
        "provider": provider,
        "items": [{"id": i["id"], "name": i["name"], "days_left": i["days_left"]} for i in items],
        "staples": staples,
        "recipes": recipes,
    }
