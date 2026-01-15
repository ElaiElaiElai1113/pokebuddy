import time
from typing import Any, Dict, Optional

import requests
from django.conf import settings

_CACHE: Dict[str, Dict[str, Any]] = {}
_CACHE_TTL = 300


def get_pokemon(name: str) -> Optional[Dict[str, Any]]:
    if not settings.POKEAPI_ENABLED:
        return None
    normalized = _normalize_name(name)
    cached = _get_cached(normalized)
    if cached:
        return cached
    url = f"{settings.POKEAPI_BASE_URL}/pokemon/{normalized}"
    try:
        response = requests.get(url, timeout=6)
        response.raise_for_status()
    except requests.RequestException:
        return None
    payload = response.json()
    _set_cached(normalized, payload)
    return payload


def extract_profile(payload: Dict[str, Any]) -> Dict[str, Any]:
    stats = {entry["stat"]["name"]: entry["base_stat"] for entry in payload.get("stats", [])}
    abilities = [entry["ability"]["name"] for entry in payload.get("abilities", [])]
    moves = [entry["move"]["name"] for entry in payload.get("moves", [])]
    types = [entry["type"]["name"] for entry in payload.get("types", [])]
    sprites = payload.get("sprites", {})
    artwork = sprites.get("other", {}).get("official-artwork", {}).get("front_default")
    sprite = sprites.get("front_default")
    return {
        "name": payload.get("name"),
        "height": payload.get("height"),
        "weight": payload.get("weight"),
        "stats": stats,
        "abilities": abilities,
        "moves": moves,
        "types": types,
        "sprite": sprite,
        "artwork": artwork,
    }


def _normalize_name(value: str) -> str:
    return value.strip().lower().replace(" ", "-")


def _get_cached(key: str) -> Optional[Dict[str, Any]]:
    cached = _CACHE.get(key)
    if not cached:
        return None
    if time.time() - cached["timestamp"] > _CACHE_TTL:
        _CACHE.pop(key, None)
        return None
    return cached["payload"]


def _set_cached(key: str, payload: Dict[str, Any]) -> None:
    _CACHE[key] = {"timestamp": time.time(), "payload": payload}
