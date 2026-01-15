import json
import sqlite3
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple
from pathlib import Path

from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods

from rag import llm, retriever
from rag import pokeapi

_SESSION_STORE: Dict[str, Dict[str, Any]] = {}
_CHAT_CACHE: Dict[str, Dict[str, Any]] = {}
_CHAT_CACHE_TTL = 180
_SESSION_DB_PATH = Path(__file__).resolve().parent.parent / "session.sqlite3"


def _parse_body(request) -> Dict[str, Any]:
    if not request.body:
        return {}
    try:
        return json.loads(request.body.decode("utf-8"))
    except json.JSONDecodeError:
        return {}


@require_http_methods(["GET"])
def health(request):
    collection = retriever.get_collection()
    return JsonResponse({
        "status": "ok",
        "collection": collection.name,
        "document_count": collection.count(),
    })


@csrf_exempt
@require_http_methods(["POST"])
def ingest(request):
    try:
        count = retriever.ingest_dataset()
    except Exception as exc:
        return JsonResponse({"status": "error", "error": str(exc)}, status=400)
    return JsonResponse({"status": "ok", "chunks_ingested": count})


@csrf_exempt
@require_http_methods(["POST"])
def chat(request):
    payload = _parse_body(request)
    message = (payload.get("message") or "").strip()
    if not message:
        return JsonResponse({"status": "error", "error": "Message is required."}, status=400)

    session_id = payload.get("session_id") or str(uuid.uuid4())
    ranking_payload = _handle_stat_ranking(message, session_id)
    if ranking_payload:
        _set_cached_chat(session_id, message, ranking_payload)
        return JsonResponse(ranking_payload)

    cached = _get_cached_chat(session_id, message)
    if cached:
        cached["session_id"] = session_id
        return JsonResponse(cached)

    pokeapi_payload = _handle_pokeapi_lookup(message, session_id)
    if pokeapi_payload:
        _set_cached_chat(session_id, message, pokeapi_payload)
        return JsonResponse(pokeapi_payload)

    list_payload = _handle_list_queries(message, session_id)
    if list_payload:
        _set_cached_chat(session_id, message, list_payload)
        return JsonResponse(list_payload)

    team_payload = _handle_team_builder(message, session_id)
    if team_payload:
        _set_cached_chat(session_id, message, team_payload)
        return JsonResponse(team_payload)

    type_payload = _handle_type_lookup(message, session_id)
    if type_payload:
        _set_cached_chat(session_id, message, type_payload)
        return JsonResponse(type_payload)

    move_payload = _handle_move_lookup(message, session_id)
    if move_payload:
        _set_cached_chat(session_id, message, move_payload)
        return JsonResponse(move_payload)

    item_payload = _handle_item_lookup(message, session_id)
    if item_payload:
        _set_cached_chat(session_id, message, item_payload)
        return JsonResponse(item_payload)

    name_candidates = retriever.find_name_candidates(message)
    intent = _infer_intent_category(message)
    if not _is_pokemon_related(message, name_candidates):
        response_payload = {
            "status": "ok",
            "answer": "I’m focused on Pokemon study help (stats, moves, types, evolution, items). Ask me anything about Pokemon!",
            "citations": [],
            "matches": 0,
            "session_id": session_id,
            "hero_image": None,
            "warning": None,
        }
        _set_cached_chat(session_id, message, response_payload)
        return JsonResponse(response_payload)

    session_state = _SESSION_STORE.get(session_id) or _get_session_state(session_id)
    last_pokemon = session_state.get("last_pokemon")
    last_topic = session_state.get("last_topic")
    focus_name = None if name_candidates else session_state.get("last_pokemon")
    results = retriever.query_collection(message, focus_name=focus_name)
    context_chunks = []
    citations = []
    for index, (doc, meta) in enumerate(zip(results.documents, results.metadatas)):
        context_chunks.append({
            "text": doc,
            "meta": meta,
        })
        citations.append({
            "id": meta.get("doc_id"),
            "name": meta.get("name"),
            "source": meta.get("source"),
            "snippet": doc[:240] + ("..." if len(doc) > 240 else ""),
            "rank": index + 1,
            "kind": meta.get("kind"),
            "types": meta.get("types"),
            "image_thumbnail": meta.get("image_thumbnail"),
            "image_sprite": meta.get("image_sprite"),
            "image_hires": meta.get("image_hires"),
        })

    hero_image = None
    for meta in results.metadatas:
        if meta.get("kind") == "pokemon":
            hero_image = meta.get("image_hires") or meta.get("image_thumbnail") or meta.get("image_sprite")
            if hero_image:
                break

    for meta in results.metadatas:
        if meta.get("kind") == "pokemon" and meta.get("name"):
            _set_session_state(session_id, meta.get("name"), intent or last_topic)
            break

    if _needs_clarification(message, intent):
        response_payload = {
            "status": "ok",
            "answer": (
                "Quick check: do you want base stats or competitive performance? "
                "If base stats, which one (attack, defense, sp. attack, sp. defense, speed, hp)?"
            ),
            "citations": [],
            "matches": 0,
            "session_id": session_id,
            "hero_image": None,
            "warning": "Clarification needed to answer accurately.",
        }
        _set_cached_chat(session_id, message, response_payload)
        return JsonResponse(response_payload)

    low_confidence = _is_low_confidence(results, name_candidates)
    if low_confidence:
        response_payload = {
            "status": "ok",
            "answer": (
                "I’m not confident I have enough grounded data to answer that. "
                "Try asking about a specific Pokemon, move, type, or item."
            ),
            "citations": [],
            "matches": 0,
            "session_id": session_id,
            "hero_image": None,
            "warning": "Low confidence: results did not meet the relevance threshold.",
        }
        _set_cached_chat(session_id, message, response_payload)
        return JsonResponse(response_payload)

    question_for_llm = _augment_question_with_memory(message, last_pokemon, last_topic)
    answer = llm.generate_answer(question_for_llm, context_chunks)
    response_payload = {
        "status": "ok",
        "answer": answer,
        "citations": citations,
        "matches": len(results.documents),
        "session_id": session_id,
        "hero_image": hero_image,
        "warning": None,
    }
    _set_cached_chat(session_id, message, response_payload)
    return JsonResponse(response_payload)


@require_http_methods(["GET"])
def autocomplete(request):
    query = request.GET.get("q", "").strip().lower()
    if not query:
        return JsonResponse({"status": "ok", "results": []})
    records = _get_pokedex_records()
    results = []
    for record in records:
        name = _record_english_name(record)
        if query in name.lower():
            results.append(name)
        if len(results) >= 8:
            break
    return JsonResponse({"status": "ok", "results": results})


def _is_pokemon_related(message: str, name_candidates) -> bool:
    if name_candidates:
        return True
    lowered = message.lower()
    keywords = [
        "pokemon",
        "type",
        "move",
        "moves",
        "ability",
        "abilities",
        "evolution",
        "evolve",
        "item",
        "items",
        "stat",
        "stats",
        "attack",
        "defense",
        "speed",
        "hp",
        "fastest",
        "slowest",
        "highest",
        "lowest",
        "top",
        "pokedex",
        "trainer",
        "gym",
        "starter",
        "egg",
        "gender",
        "height",
        "weight",
    ]
    return any(keyword in lowered for keyword in keywords)


_POKEDEX_CACHE: Optional[List[Dict[str, Any]]] = None
_ITEMS_CACHE: Optional[List[Dict[str, Any]]] = None
_MOVES_CACHE: Optional[List[Dict[str, Any]]] = None
_TYPES_CACHE: Optional[List[Dict[str, Any]]] = None


def _get_pokedex_records() -> List[Dict[str, Any]]:
    global _POKEDEX_CACHE
    if _POKEDEX_CACHE is not None:
        return _POKEDEX_CACHE
    data_path = Path(__file__).resolve().parent.parent / "data" / "pokedex.json"
    if not data_path.exists():
        _POKEDEX_CACHE = []
        return _POKEDEX_CACHE
    _POKEDEX_CACHE = json.loads(data_path.read_text(encoding="utf-8"))
    return _POKEDEX_CACHE


def _get_item_records() -> List[Dict[str, Any]]:
    global _ITEMS_CACHE
    if _ITEMS_CACHE is not None:
        return _ITEMS_CACHE
    data_path = Path(__file__).resolve().parent.parent / "data" / "items.json"
    if not data_path.exists():
        _ITEMS_CACHE = []
        return _ITEMS_CACHE
    _ITEMS_CACHE = json.loads(data_path.read_text(encoding="utf-8"))
    return _ITEMS_CACHE


def _get_move_records() -> List[Dict[str, Any]]:
    global _MOVES_CACHE
    if _MOVES_CACHE is not None:
        return _MOVES_CACHE
    data_path = Path(__file__).resolve().parent.parent / "data" / "moves.json"
    if not data_path.exists():
        _MOVES_CACHE = []
        return _MOVES_CACHE
    _MOVES_CACHE = json.loads(data_path.read_text(encoding="utf-8"))
    return _MOVES_CACHE


def _get_type_records() -> List[Dict[str, Any]]:
    global _TYPES_CACHE
    if _TYPES_CACHE is not None:
        return _TYPES_CACHE
    data_path = Path(__file__).resolve().parent.parent / "data" / "types.json"
    if not data_path.exists():
        _TYPES_CACHE = []
        return _TYPES_CACHE
    _TYPES_CACHE = json.loads(data_path.read_text(encoding="utf-8"))
    return _TYPES_CACHE


def _handle_stat_ranking(message: str, session_id: str) -> Optional[Dict[str, Any]]:
    query = message.lower()
    parsed = _parse_stat_query(query)
    if not parsed:
        return None
    stat_key, limit, direction = parsed
    records = _get_pokedex_records()
    if not records:
        return None

    ranked = []
    for record in records:
        base = record.get("base") or {}
        value = _get_base_stat_value(base, stat_key)
        if value is None:
            continue
        ranked.append((record, value))

    ranked.sort(key=lambda item: item[1], reverse=(direction == "desc"))
    top_entries = ranked[:limit]
    if not top_entries:
        return None

    title = "highest" if direction == "desc" else "lowest"
    readable_stat = stat_key.replace("sp.", "sp ").title()
    lines = [f"Here are the {limit} Pokemon with the {title} {readable_stat} (from the local dataset):"]
    citations = []
    hero_image = None
    for index, (record, value) in enumerate(top_entries, start=1):
        name = record.get("name", {})
        if isinstance(name, dict):
            name = name.get("english") or name.get("en") or str(name)
        lines.append(f"- {index}. {name} — {readable_stat}: {value}")
        image = record.get("image") or {}
        thumb = image.get("thumbnail") if isinstance(image, dict) else None
        sprite = image.get("sprite") if isinstance(image, dict) else None
        hires = image.get("hires") if isinstance(image, dict) else None
        if hero_image is None:
            hero_image = hires or thumb or sprite
        citations.append({
            "id": record.get("id"),
            "name": name,
            "source": "pokedex.json",
            "snippet": f"Base stats: {record.get('base')}",
            "rank": index,
            "kind": "pokemon",
            "types": ", ".join(record.get("type") or []),
            "image_thumbnail": thumb,
            "image_sprite": sprite,
            "image_hires": hires,
        })

    return {
        "status": "ok",
        "answer": "\n".join(lines),
        "citations": citations,
        "matches": len(top_entries),
        "session_id": session_id,
        "hero_image": hero_image,
    }


def _handle_item_lookup(message: str, session_id: str) -> Optional[Dict[str, Any]]:
    query = message.lower()
    if not any(token in query for token in ["item", "items", "held", "ball", "potion"]):
        return None

    records = _get_item_records()
    if not records:
        return None

    normalized = _normalize_text(query)
    compact_query = _normalize_compact(query)
    matches = []
    for record in records:
        name = record.get("name")
        if isinstance(name, dict):
            name = name.get("english") or name.get("en") or ""
        if not name:
            continue
        normalized_name = _normalize_text(name)
        compact_name = _normalize_compact(name)
        if f" {normalized_name} " in normalized or compact_name in compact_query:
            matches.append(record)

    if not matches:
        return None

    item = matches[0]
    name = item.get("name")
    if isinstance(name, dict):
        name = name.get("english") or name.get("en") or str(name)
    description = item.get("description", "No description available.")
    category = item.get("type", "Item")

    answer_lines = [
        f"Here’s what I found for {name}.",
        f"- Category: {category}",
        f"- Description: {description}",
    ]
    citations = [{
        "id": item.get("id"),
        "name": name,
        "source": "items.json",
        "snippet": description,
        "rank": 1,
        "kind": "item",
    }]
    return {
        "status": "ok",
        "answer": "\n".join(answer_lines),
        "citations": citations,
        "matches": 1,
        "session_id": session_id,
        "hero_image": None,
    }


def _handle_pokeapi_lookup(message: str, session_id: str) -> Optional[Dict[str, Any]]:
    if not _is_pokeapi_query(message):
        return None

    name_candidates = retriever.find_name_candidates(message)
    session_state = _SESSION_STORE.get(session_id, {})
    if not name_candidates and not _is_followup_question(message):
        return None
    pokemon_name = name_candidates[0] if name_candidates else session_state.get("last_pokemon")
    if not pokemon_name:
        return None

    payload = pokeapi.get_pokemon(pokemon_name)
    if not payload:
        if _wants_moves(message):
            return {
                "status": "ok",
                "answer": (
                    "I couldn’t reach PokeAPI for learnset data. The local dataset doesn’t include "
                    "Pokemon learnsets, so I can’t list moves right now."
                ),
                "citations": [],
                "matches": 0,
                "session_id": session_id,
                "hero_image": None,
                "warning": "PokeAPI is unavailable right now. Falling back to local data only.",
            }
        return None

    profile = pokeapi.extract_profile(payload)
    answer_lines = [
        f"Here’s what PokeAPI has for {pokemon_name.title()}.",
        "Key facts:",
    ]
    hero_image = profile.get("artwork") or profile.get("sprite")

    if _wants_moves(message):
        moves = profile.get("moves", [])
        if moves:
            formatted_moves = _format_move_list(moves[:12])
            answer_lines.append("- Moves (sample):")
            answer_lines.extend([f"  • {move}" for move in formatted_moves])
        else:
            answer_lines.append("- Moves: not available from PokeAPI.")

    if _wants_abilities(message):
        abilities = profile.get("abilities", [])
        if abilities:
            formatted = _format_name_list(abilities)
            answer_lines.append(f"- Abilities: {', '.join(formatted)}")

    if _wants_stats(message):
        stats = profile.get("stats", {})
        if stats:
            formatted_stats = ", ".join(
                f"{key.replace('-', ' ').title()} {value}" for key, value in stats.items()
            )
            answer_lines.append(f"- Base stats: {formatted_stats}")

    if _wants_profile(message):
        height = profile.get("height")
        weight = profile.get("weight")
        if height is not None and weight is not None:
            answer_lines.append(f"- Height: {height}, Weight: {weight}")

    if _wants_type(message):
        types = profile.get("types", [])
        if types:
            formatted = _format_name_list(types)
            answer_lines.append(f"- Types: {', '.join(formatted)}")

    if _wants_image(message):
        answer_lines.append("- Image: included above if available.")

    citations = [{
        "id": profile.get("name") or pokemon_name,
        "name": pokemon_name.title(),
        "source": "pokeapi.co",
        "snippet": "PokeAPI pokemon endpoint",
        "rank": 1,
        "kind": "pokemon",
        "image_thumbnail": profile.get("sprite"),
        "image_hires": profile.get("artwork"),
        "types": ", ".join(profile.get("types", [])),
    }]

    return {
        "status": "ok",
        "answer": "\n".join(answer_lines),
        "citations": citations,
        "matches": 1,
        "session_id": session_id,
        "hero_image": hero_image,
        "warning": None,
    }


def _handle_move_lookup(message: str, session_id: str) -> Optional[Dict[str, Any]]:
    query = message.lower()
    if "move" not in query and "moves" not in query:
        return None

    records = _get_move_records()
    if not records:
        return None

    normalized = _normalize_text(query)
    matches = []
    for record in records:
        name = record.get("ename") or ""
        if not name:
            continue
        if f" {_normalize_text(name)} " in normalized:
            matches.append(record)

    if not matches:
        return None

    move = matches[0]
    name = move.get("ename") or move.get("cname") or "Move"
    answer_lines = [
        f"Here’s what I found for {name}.",
        f"- Type: {move.get('type', 'Unknown')}",
        f"- Category: {move.get('category', 'Unknown')}",
        f"- Power: {move.get('power', 'Unknown')}",
        f"- Accuracy: {move.get('accuracy', 'Unknown')}",
        f"- PP: {move.get('pp', 'Unknown')}",
    ]
    citations = [{
        "id": move.get("id"),
        "name": name,
        "source": "moves.json",
        "snippet": f"Type {move.get('type')}, Power {move.get('power')}, Accuracy {move.get('accuracy')}",
        "rank": 1,
        "kind": "move",
    }]
    return {
        "status": "ok",
        "answer": "\n".join(answer_lines),
        "citations": citations,
        "matches": 1,
        "session_id": session_id,
        "hero_image": None,
    }


def _handle_type_lookup(message: str, session_id: str) -> Optional[Dict[str, Any]]:
    query = message.lower()
    if "type" not in query and "weak" not in query and "strong" not in query and "matchup" not in query:
        return None

    records = _get_type_records()
    if not records:
        return None

    normalized = _normalize_text(query)
    target = None
    for record in records:
        name = record.get("english") or ""
        if not name:
            continue
        if f" {_normalize_text(name)} " in normalized:
            target = record
            break
    if not target:
        return None

    name = target.get("english") or "Type"
    weak_to = _invert_effective_types(records, name)
    answer_lines = [
        f"Here’s the matchup overview for {name} type.",
        f"- Super effective vs: {', '.join(target.get('effective', []) or []) or 'None listed'}",
        f"- Not very effective vs: {', '.join(target.get('ineffective', []) or []) or 'None listed'}",
        f"- No effect vs: {', '.join(target.get('no_effect', []) or []) or 'None listed'}",
    ]
    if weak_to:
        answer_lines.append(f"- Weak to: {', '.join(weak_to)}")
    citations = [{
        "id": name,
        "name": name,
        "source": "types.json",
        "snippet": f"Effective: {target.get('effective', [])}",
        "rank": 1,
        "kind": "type",
    }]
    return {
        "status": "ok",
        "answer": "\n".join(answer_lines),
        "citations": citations,
        "matches": 1,
        "session_id": session_id,
        "hero_image": None,
    }


def _handle_list_queries(message: str, session_id: str) -> Optional[Dict[str, Any]]:
    query = message.lower()
    if "top" in query or "fastest" in query or "slowest" in query:
        return None

    records = _get_pokedex_records()
    if not records:
        return None

    if "egg" in query and "group" in query:
        group = _extract_egg_group(query)
        if not group:
            return None
        matches = []
        for record in records:
            profile = record.get("profile") or {}
            egg = profile.get("egg") if isinstance(profile, dict) else None
            if not egg:
                continue
            egg_values = [item.lower() for item in egg] if isinstance(egg, list) else [str(egg).lower()]
            if group.lower() in egg_values:
                matches.append(record)
        return _format_list_response(f"Egg group: {group}", matches, session_id)

    if "type" in query:
        target_type = _extract_type_name(query, _get_type_records())
        if not target_type:
            return None
        matches = [
            record
            for record in records
            if target_type in (record.get("type") or [])
        ]
        return _format_list_response(f"{target_type} type Pokemon", matches, session_id)

    return None


def _handle_team_builder(message: str, session_id: str) -> Optional[Dict[str, Any]]:
    query = message.lower()
    if "team" not in query and "build" not in query:
        return None

    records = _get_pokedex_records()
    if not records:
        return None

    name_candidates = retriever.find_name_candidates(message)
    anchor = name_candidates[0] if name_candidates else None
    if not anchor:
        return {
            "status": "ok",
            "answer": "Tell me a Pokemon to build around, like “Build a team around Charizard.”",
            "citations": [],
            "matches": 0,
            "session_id": session_id,
            "hero_image": None,
        }

    anchor_record = _find_pokedex_record(records, anchor)
    if not anchor_record:
        return None

    weaknesses = _collect_weaknesses(anchor_record, _get_type_records())
    suggestions = _pick_team_suggestions(records, weaknesses, anchor_record)

    lines = [f"Here’s a starter team built around {anchor}:"]
    lines.append(f"- Anchor: {anchor}")
    for index, record in enumerate(suggestions, start=1):
        name = _record_english_name(record)
        types = ", ".join(record.get("type") or [])
        lines.append(f"- {index}. {name} ({types})")

    citations = []
    hero_image = None
    for rank, record in enumerate([anchor_record] + suggestions, start=1):
        name = _record_english_name(record)
        image = record.get("image") or {}
        thumb = image.get("thumbnail") if isinstance(image, dict) else None
        sprite = image.get("sprite") if isinstance(image, dict) else None
        hires = image.get("hires") if isinstance(image, dict) else None
        if hero_image is None:
            hero_image = hires or thumb or sprite
        citations.append({
            "id": record.get("id"),
            "name": name,
            "source": "pokedex.json",
            "snippet": f"Types: {record.get('type')}",
            "rank": rank,
            "kind": "pokemon",
            "types": ", ".join(record.get("type") or []),
            "image_thumbnail": thumb,
            "image_sprite": sprite,
            "image_hires": hires,
        })

    return {
        "status": "ok",
        "answer": "\n".join(lines),
        "citations": citations,
        "matches": len(citations),
        "session_id": session_id,
        "hero_image": hero_image,
    }


def _parse_stat_query(query: str) -> Optional[Tuple[str, int, str]]:
    if "fastest" in query:
        return ("speed", 1, "desc")
    if "slowest" in query:
        return ("speed", 1, "asc")

    stat_map = {
        "hp": "hp",
        "attack": "attack",
        "defense": "defense",
        "speed": "speed",
        "sp. attack": "sp. attack",
        "sp attack": "sp. attack",
        "special attack": "sp. attack",
        "sp. defense": "sp. defense",
        "sp defense": "sp. defense",
        "special defense": "sp. defense",
    }
    stat_key = None
    for key in stat_map:
        if key in query:
            stat_key = stat_map[key]
            break
    if not stat_key:
        return None

    limit = 3
    for token in query.split():
        if token.isdigit():
            limit = max(1, min(10, int(token)))
            break
    direction = "desc"
    if any(token in query for token in ["lowest", "slowest", "weakest"]):
        direction = "asc"
    return (stat_key, limit, direction)


def _normalize_text(value: str) -> str:
    lowered = value.lower()
    cleaned = "".join(char if char.isalnum() or char.isspace() else " " for char in lowered)
    return f" {' '.join(cleaned.split())} "


def _is_pokeapi_query(message: str) -> bool:
    lowered = message.lower()
    return any(
        token in lowered
        for token in [
            "move",
            "moves",
            "learnset",
            "ability",
            "abilities",
            "stat",
            "stats",
            "attack",
            "defense",
            "speed",
            "hp",
            "height",
            "weight",
            "type",
            "image",
            "picture",
            "sprite",
            "show me",
        ]
    )


def _wants_moves(message: str) -> bool:
    lowered = message.lower()
    return "move" in lowered or "moves" in lowered or "learnset" in lowered


def _wants_abilities(message: str) -> bool:
    lowered = message.lower()
    return "ability" in lowered or "abilities" in lowered


def _wants_stats(message: str) -> bool:
    lowered = message.lower()
    return any(token in lowered for token in ["stat", "stats", "attack", "defense", "speed", "hp"])


def _wants_profile(message: str) -> bool:
    lowered = message.lower()
    return any(token in lowered for token in ["height", "weight"])


def _wants_type(message: str) -> bool:
    lowered = message.lower()
    return "type" in lowered


def _wants_image(message: str) -> bool:
    lowered = message.lower()
    return any(token in lowered for token in ["image", "picture", "sprite", "show me"])


def _is_followup_question(message: str) -> bool:
    lowered = message.lower()
    return any(token in lowered for token in ["its", "their", "that one", "this one", "that pokemon", "this pokemon"])


def _format_name_list(values: List[str]) -> List[str]:
    return [_format_title(value) for value in values]


def _format_move_list(values: List[str]) -> List[str]:
    return [_format_title(value) for value in values]


def _format_title(value: str) -> str:
    return value.replace("-", " ").title()


def _normalize_compact(value: str) -> str:
    lowered = value.lower()
    cleaned = "".join(char for char in lowered if char.isalnum())
    return cleaned


def _invert_effective_types(records: List[Dict[str, Any]], target: str) -> List[str]:
    weak_to = []
    for record in records:
        effective = record.get("effective") or []
        if target in effective:
            name = record.get("english")
            if name:
                weak_to.append(name)
    return weak_to


def _extract_type_name(query: str, type_records: List[Dict[str, Any]]) -> Optional[str]:
    normalized = _normalize_text(query)
    for record in type_records:
        name = record.get("english")
        if not name:
            continue
        if f" {_normalize_text(name)} " in normalized:
            return name
    return None


def _extract_egg_group(query: str) -> Optional[str]:
    normalized = _normalize_text(query)
    known = [
        "monster",
        "water 1",
        "water 2",
        "water 3",
        "bug",
        "flying",
        "field",
        "fairy",
        "grass",
        "human-like",
        "mineral",
        "amorphous",
        "dragon",
        "undiscovered",
        "ditto",
    ]
    for group in known:
        if f" {group} " in normalized:
            return group.title()
    return None


def _format_list_response(title: str, matches: List[Dict[str, Any]], session_id: str) -> Optional[Dict[str, Any]]:
    if not matches:
        return {
            "status": "ok",
            "answer": f"I couldn't find any matches for {title}.",
            "citations": [],
            "matches": 0,
            "session_id": session_id,
            "hero_image": None,
        }
    limit = min(10, len(matches))
    lines = [f"Here are {limit} results for {title}:"]
    citations = []
    hero_image = None
    for index, record in enumerate(matches[:limit], start=1):
        name = record.get("name", {})
        if isinstance(name, dict):
            name = name.get("english") or name.get("en") or str(name)
        lines.append(f"- {index}. {name}")
        image = record.get("image") or {}
        thumb = image.get("thumbnail") if isinstance(image, dict) else None
        sprite = image.get("sprite") if isinstance(image, dict) else None
        hires = image.get("hires") if isinstance(image, dict) else None
        if hero_image is None:
            hero_image = hires or thumb or sprite
        citations.append({
            "id": record.get("id"),
            "name": name,
            "source": "pokedex.json",
            "snippet": f"Types: {record.get('type')}",
            "rank": index,
            "kind": "pokemon",
            "types": ", ".join(record.get("type") or []),
            "image_thumbnail": thumb,
            "image_sprite": sprite,
            "image_hires": hires,
        })
    if len(matches) > limit:
        lines.append(f"...and {len(matches) - limit} more.")

    return {
        "status": "ok",
        "answer": "\n".join(lines),
        "citations": citations,
        "matches": len(matches),
        "session_id": session_id,
        "hero_image": hero_image,
    }


def _get_base_stat_value(base: Dict[str, Any], stat_key: str) -> Optional[int]:
    if stat_key in base:
        return base.get(stat_key)
    title_key = stat_key.replace("sp.", "Sp.").title()
    if title_key in base:
        return base.get(title_key)
    # Normalize keys for safety.
    lowered = {str(key).lower(): value for key, value in base.items()}
    return lowered.get(stat_key.lower())


def _find_pokedex_record(records: List[Dict[str, Any]], name: str) -> Optional[Dict[str, Any]]:
    target = name.lower()
    for record in records:
        record_name = _record_english_name(record).lower()
        if record_name == target:
            return record
    return None


def _record_english_name(record: Dict[str, Any]) -> str:
    name = record.get("name", {})
    if isinstance(name, dict):
        return name.get("english") or name.get("en") or str(name)
    return str(name)


def _collect_weaknesses(record: Dict[str, Any], type_records: List[Dict[str, Any]]) -> List[str]:
    types = record.get("type") or []
    weaknesses = set()
    for poke_type in types:
        weaknesses.update(_invert_effective_types(type_records, poke_type))
    return sorted(weaknesses)


def _pick_team_suggestions(
    records: List[Dict[str, Any]],
    weaknesses: List[str],
    anchor_record: Dict[str, Any],
) -> List[Dict[str, Any]]:
    suggestions = []
    anchor_name = _record_english_name(anchor_record).lower()
    anchor_types = {t.lower() for t in (anchor_record.get("type") or [])}
    used_names = {anchor_name}
    used_types = set(anchor_types)
    for weakness in weaknesses:
        for record in records:
            name = _record_english_name(record)
            if name.lower() in used_names:
                continue
            if _is_same_line(anchor_record, record):
                continue
            record_types = [t.lower() for t in (record.get("type") or [])]
            if any(t in used_types for t in record_types):
                continue
            if _type_is_effective_against(record_types, weakness.lower()):
                suggestions.append(record)
                used_names.add(name.lower())
                used_types.update(record_types)
                break
        if len(suggestions) >= 5:
            break
    if len(suggestions) < 5:
        for record in records:
            name = _record_english_name(record)
            if name.lower() in used_names:
                continue
            if _is_same_line(anchor_record, record):
                continue
            record_types = [t.lower() for t in (record.get("type") or [])]
            if any(t in used_types for t in record_types):
                continue
            suggestions.append(record)
            used_names.add(name.lower())
            used_types.update(record_types)
            if len(suggestions) >= 5:
                break
    return suggestions


def _type_is_effective_against(types: List[str], target_type: str) -> bool:
    type_records = _get_type_records()
    target = target_type.lower()
    for poke_type in types:
        for record in type_records:
            name = (record.get("english") or "").lower()
            if name == poke_type.lower():
                effective = [item.lower() for item in record.get("effective", []) or []]
                if target in effective:
                    return True
    return False


def _is_same_line(anchor_record: Dict[str, Any], record: Dict[str, Any]) -> bool:
    anchor_id = anchor_record.get("id")
    if not anchor_id:
        return False
    anchor_evo = str(anchor_record.get("evolution") or "")
    record_evo = str(record.get("evolution") or "")
    record_id = record.get("id")
    if record_id and str(record_id) in anchor_evo:
        return True
    if str(anchor_id) in record_evo:
        return True
    return False


def _get_cached_chat(session_id: str, message: str) -> Dict[str, Any]:
    cache_key = f"{session_id}:{message.lower().strip()}"
    cached = _CHAT_CACHE.get(cache_key)
    if not cached:
        return {}
    if time.time() - cached["timestamp"] > _CHAT_CACHE_TTL:
        _CHAT_CACHE.pop(cache_key, None)
        return {}
    return cached["payload"]


def _set_cached_chat(session_id: str, message: str, payload: Dict[str, Any]) -> None:
    cache_key = f"{session_id}:{message.lower().strip()}"
    _CHAT_CACHE[cache_key] = {"timestamp": time.time(), "payload": payload}


def _init_session_db() -> None:
    with sqlite3.connect(_SESSION_DB_PATH) as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS sessions (session_id TEXT PRIMARY KEY, last_pokemon TEXT, last_topic TEXT, updated_at REAL)"
        )
        _ensure_column(conn, "sessions", "last_topic")
        conn.commit()


def _get_session_state(session_id: str) -> Dict[str, Any]:
    _init_session_db()
    with sqlite3.connect(_SESSION_DB_PATH) as conn:
        row = conn.execute(
            "SELECT last_pokemon, last_topic FROM sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()
    if row and row[0]:
        state = {"last_pokemon": row[0], "last_topic": row[1]}
        _SESSION_STORE[session_id] = state
        return state
    return {}


def _set_session_state(session_id: str, last_pokemon: str, last_topic: Optional[str]) -> None:
    _init_session_db()
    _SESSION_STORE[session_id] = {"last_pokemon": last_pokemon, "last_topic": last_topic}
    with sqlite3.connect(_SESSION_DB_PATH) as conn:
        conn.execute(
            "INSERT INTO sessions (session_id, last_pokemon, last_topic, updated_at) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(session_id) DO UPDATE SET last_pokemon=excluded.last_pokemon, last_topic=excluded.last_topic, updated_at=excluded.updated_at",
            (session_id, last_pokemon, last_topic, time.time()),
        )
        conn.commit()


def _is_low_confidence(results: retriever.RetrievalResult, name_candidates: List[str]) -> bool:
    if name_candidates:
        return False
    if not results.documents:
        return True
    if not results.distances:
        return False
    min_distance = min(results.distances)
    return min_distance > 0.55


def _ensure_column(conn: sqlite3.Connection, table: str, column: str) -> None:
    existing = {
        row[1] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
    }
    if column not in existing:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} TEXT")


def _infer_intent_category(message: str) -> Optional[str]:
    lowered = message.lower()
    if "team" in lowered:
        return "team"
    if "compare" in lowered or " vs " in lowered or "versus" in lowered:
        return "compare"
    if "evolution" in lowered or "evolve" in lowered or "line" in lowered:
        return "evolution"
    if "move" in lowered or "moves" in lowered or "learnset" in lowered:
        return "moves"
    if "item" in lowered or "items" in lowered:
        return "items"
    if "type" in lowered or "matchup" in lowered or "weak" in lowered:
        return "type"
    if any(token in lowered for token in ["stat", "stats", "attack", "defense", "speed", "hp"]):
        return "stats"
    if "ability" in lowered or "abilities" in lowered:
        return "abilities"
    if "height" in lowered or "weight" in lowered:
        return "profile"
    return None


def _needs_clarification(message: str, intent: Optional[str]) -> bool:
    lowered = message.lower()
    ambiguous = any(token in lowered for token in ["strongest", "best", "top", "greatest", "powerful"])
    if not ambiguous:
        return False
    if intent in {"stats", "team", "moves", "items", "type"}:
        return False
    return True


def _augment_question_with_memory(message: str, last_pokemon: Optional[str], last_topic: Optional[str]) -> str:
    if not last_pokemon:
        return message
    if _is_followup_question(message) or "it" in message.lower():
        topic = f" about {last_topic}" if last_topic else ""
        return f"{message} (about {last_pokemon}{topic})"
    return message
