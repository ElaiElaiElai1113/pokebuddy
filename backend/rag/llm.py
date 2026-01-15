from typing import Dict, List
import requests
import json
from pathlib import Path
from django.conf import settings

from django.conf import settings


def generate_answer(question: str, context_chunks: List[Dict[str, str]]) -> str:
    if settings.POKEBUDDY_OPENAI_API_KEY:
        return _generate_with_openai(question, context_chunks)
    if settings.OLLAMA_ENABLED:
        return _generate_with_ollama(question, context_chunks)
    return _generate_extractive(question, context_chunks)


def _generate_with_openai(question: str, context_chunks: List[Dict[str, str]]) -> str:
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise ImportError("OpenAI client missing. Install openai or unset OPENAI_API_KEY.") from exc

    client = OpenAI(api_key=settings.POKEBUDDY_OPENAI_API_KEY)
    sources_text = "\n".join(
        f"[{index + 1}] {chunk['text']}" for index, chunk in enumerate(context_chunks)
    )

    system_prompt = (
        "You are Pokebuddy, a study coach for Pokemon data. "
        "Structure responses as:\n"
        "Key facts (bullets, with citations) -> Answer -> Next step (one suggestion).\n"
        "Answer using the provided sources. If a detail is not in the sources, you may use general "
        "knowledge only if you are confident; label it as 'General knowledge:'. "
        "If you are unsure, say you don't know. "
        "Cite sources inline using [number] when you use them. "
        "Prefer concise, structured answers with short sections and bullets."
    )
    user_prompt = f"Question: {question}\n\nSources:\n{sources_text}"

    response = client.chat.completions.create(
        model=settings.POKEBUDDY_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
    )
    return response.choices[0].message.content.strip()


def _generate_with_ollama(question: str, context_chunks: List[Dict[str, str]]) -> str:
    sources_text = "\n".join(
        f"[{index + 1}] {chunk['text']}" for index, chunk in enumerate(context_chunks)
    )
    system_prompt = (
        "You are Pokebuddy, a study coach for Pokemon data. "
        "Structure responses as:\n"
        "Key facts (bullets, with citations) -> Answer -> Next step (one suggestion).\n"
        "Use the sources when they are relevant. You may use general knowledge only if the sources "
        "do not contain the needed information and you are confident. "
        "If unsure, say you don't know. "
        "Cite sources inline using [number] when you use them. "
        "If you answer from general knowledge, say so clearly with the label 'General knowledge:'. "
        "Keep the answer concise and structured. "
        "Avoid inventing stats, moves, or items not in sources."
    )
    user_prompt = f"Question: {question}\n\nSources:\n{sources_text}"
    payload = {
        "model": settings.OLLAMA_MODEL,
        "prompt": f"{system_prompt}\n\n{user_prompt}",
        "stream": False,
    }
    try:
        response = requests.post(
            f"{settings.OLLAMA_BASE_URL}/api/generate",
            json=payload,
            timeout=30,
        )
        response.raise_for_status()
    except requests.RequestException:
        return _generate_extractive(question, context_chunks)
    data = response.json()
    return data.get("response", "").strip() or _generate_extractive(question, context_chunks)


def _generate_extractive(question: str, context_chunks: List[Dict[str, str]]) -> str:
    if not context_chunks:
        return "I don't have enough data in the study set to answer that yet."

    if _is_compare_question(question):
        comparison = _format_comparison_answer(question, context_chunks)
        if comparison:
            return comparison

    primary = context_chunks[0]
    meta = primary.get("meta", {})
    kind = meta.get("kind", "pokemon")

    if kind == "pokemon":
        return _format_pokemon_answer(question, meta, context_chunks)
    if kind == "type":
        return _format_type_answer(question, meta, context_chunks)
    if kind == "move":
        return _format_move_answer(meta, context_chunks)
    if kind == "item":
        return _format_item_answer(meta, context_chunks)

    lines = ["Here is what I found in the study set:"]
    for index, chunk in enumerate(context_chunks[:3]):
        lines.append(f"- {chunk['text']} [{index + 1}]")
    return "\n".join(lines)


def _format_pokemon_answer(question: str, meta: Dict, context_chunks: List[Dict[str, str]]) -> str:
    name = meta.get("name", "This Pokemon")
    types = _split_list(meta.get("types"))
    intent = _infer_intent(question)
    type_label = "/".join(types) if types else "Pokemon"
    lines = [
        f"Here’s what I found for {name}.",
        f"{name} is a {type_label} type.",
    ]

    if intent["type_info"]:
        type_doc = next((chunk for chunk in context_chunks if chunk.get("meta", {}).get("kind") == "type"), None)
        if type_doc:
            type_meta = type_doc.get("meta", {})
            effective = _format_list(type_meta.get("effective"))
            ineffective = _format_list(type_meta.get("ineffective"))
            no_effect = _format_list(type_meta.get("no_effect"))
            weak_to = _format_list(type_meta.get("weak_to"))
            if intent["defensive"] and weak_to:
                lines.append("Defensive matchups:")
                lines.append(f"- Weak to: {weak_to}")
            if intent["offensive"]:
                lines.append("Type advantages:")
                lines.append(f"- Super effective vs: {effective or 'None listed'}")
                lines.append(f"- Not very effective vs: {ineffective or 'None listed'}")
                lines.append(f"- No effect vs: {no_effect or 'None listed'}")

    text = context_chunks[0].get("text", "")
    image_only = intent["image"] and not any(
        [intent["stats"], intent["abilities"], intent["evolution"], intent["profile"]]
    )
    abilities = meta.get("abilities") or _extract_field_from_text(text, "Abilities")
    base_stats = meta.get("base") or _extract_field_from_text(text, "Base")
    evolution = meta.get("evolution") or _extract_field_from_text(text, "Evolution")
    species = meta.get("species") or _extract_field_from_text(text, "Species")
    profile = _extract_field_from_text(text, "Profile")
    profile_fields = _parse_profile(profile)
    moves = _extract_field_from_text(text, "Moves")

    if abilities and (intent["abilities"] or intent["overview"]) and not image_only:
        lines.append("Abilities:")
        lines.append(f"- {abilities}")
    if base_stats and (intent["stats"] or intent["overview"]) and not image_only:
        lines.append("Base stats:")
        lines.append(f"- {base_stats}")
    if evolution and (intent["evolution"] or intent["overview"]) and not image_only:
        lines.append("Evolution line:")
        lines.append(f"- {_format_evolution_line(evolution)}")
    if species and (intent["identity"] or intent["overview"]) and not image_only:
        lines.append("Species:")
        lines.append(f"- {species}")
    if profile_fields and (intent["profile"] or intent["overview"]) and not image_only:
        lines.append("Profile:")
        for key in ["height", "weight", "egg", "gender"]:
            if key in profile_fields:
                label = "Egg groups" if key == "egg" else key.capitalize()
                lines.append(f"- {label}: {profile_fields[key]}")
    if intent["profile"] and profile and not profile_fields and not image_only:
        lines.append("Profile:")
        lines.append(f"- {profile}")
    if moves and (intent["moves"] or intent["overview"]) and not image_only:
        lines.append("Moves:")
        lines.append(f"- {_summarize_long_field(moves)}")
    elif intent["moves"] and not image_only:
        lines.append("Moves:")
        lines.append("- Learnset data isn’t included in this dataset.")

    if intent["summary"] and base_stats and not image_only:
        lines.append("Study summary:")
        lines.append("- Review type matchups and base stats when picking roles.")

    description = meta.get("description") or _extract_field_from_text(text, "Description")
    if description and (intent["description"] or intent["overview"]) and not image_only:
        lines.append("Study note:")
        lines.append(f"- {description}")

    if intent["image"]:
        lines.append("Image:")
        lines.append("- Check the source card for the sprite/thumbnail.")

    lines.append("Sources: " + _format_citations(context_chunks))
    return "\n".join(lines)


def _format_type_answer(question: str, meta: Dict, context_chunks: List[Dict[str, str]]) -> str:
    name = meta.get("name", "This type")
    lines = [f"Here’s the matchup overview for {name} type."]
    intent = _infer_intent(question)
    weak_to = _format_list(meta.get("weak_to"))
    if intent["offensive"] or (intent["type_info"] and not intent["defensive"]):
        lines.append("Type advantages:")
        lines.append(f"- Super effective vs: {_format_list(meta.get('effective')) or 'None listed'}")
        lines.append(f"- Not very effective vs: {_format_list(meta.get('ineffective')) or 'None listed'}")
        lines.append(f"- No effect vs: {_format_list(meta.get('no_effect')) or 'None listed'}")
    if intent["defensive"] and weak_to:
        lines.append("Defensive matchups:")
        lines.append(f"- Weak to: {weak_to}")
    lines.append("Sources: " + _format_citations(context_chunks))
    return "\n".join(lines)


def _format_move_answer(meta: Dict, context_chunks: List[Dict[str, str]]) -> str:
    name = meta.get("name", "This move")
    lines = [f"Here are the details I have for {name}."]
    lines.append("Key stats:")
    lines.append(f"- Type: {meta.get('move_type', 'Unknown')}")
    lines.append(f"- Category: {meta.get('category', 'Unknown')}")
    lines.append(f"- Power: {meta.get('power', 'Unknown')}")
    lines.append(f"- Accuracy: {meta.get('accuracy', 'Unknown')}")
    lines.append(f"- PP: {meta.get('pp', 'Unknown')}")
    lines.append("Sources: " + _format_citations(context_chunks))
    return "\n".join(lines)


def _format_item_answer(meta: Dict, context_chunks: List[Dict[str, str]]) -> str:
    name = meta.get("name", "This item")
    lines = [f"Here’s the summary for {name}."]
    lines.append(f"- Category: {meta.get('item_type', 'Unknown')}")
    description = meta.get("description")
    if description:
        lines.append(f"- Description: {description}")
    lines.append("Sources: " + _format_citations(context_chunks))
    return "\n".join(lines)


def _format_list(value) -> str:
    if not value:
        return ""
    if isinstance(value, list):
        return ", ".join(str(item) for item in value)
    return str(value)


def _split_list(value) -> List[str]:
    if not value:
        return []
    if isinstance(value, list):
        return [str(item) for item in value]
    return [item.strip() for item in str(value).split(",") if item.strip()]


def _is_compare_question(question: str) -> bool:
    lowered = question.lower()
    return "compare" in lowered or " vs " in lowered or "versus" in lowered


def _format_comparison_answer(question: str, context_chunks: List[Dict[str, str]]) -> str:
    pokemon_chunks = [chunk for chunk in context_chunks if chunk.get("meta", {}).get("kind") == "pokemon"]
    if len(pokemon_chunks) < 2:
        return ""

    lines = ["Here’s a quick side-by-side comparison:"]
    intent = _infer_intent(question)
    for index, chunk in enumerate(pokemon_chunks[:3]):
        meta = chunk.get("meta", {})
        name = meta.get("name", f"Pokemon {index + 1}")
        types = _split_list(meta.get("types"))
        text = chunk.get("text", "")
        lines.append(f"- {name}: {'/'.join(types) if types else 'Unknown type'}")
        evolution = meta.get("evolution") or _extract_field_from_text(text, "Evolution")
        if evolution and (intent["evolution"] or intent["overview"]):
            lines.append(f"  Evolution: {_format_evolution_line(evolution)}")
        base_stats = meta.get("base") or _extract_field_from_text(text, "Base")
        if base_stats and (intent["stats"] or intent["overview"]):
            lines.append(f"  Base stats: {base_stats}")

    lines.append("Sources: " + _format_citations(pokemon_chunks))
    return "\n".join(lines)


def _format_citations(chunks: List[Dict[str, str]]) -> str:
    labels = []
    for index, chunk in enumerate(chunks[:4]):
        name = chunk.get("meta", {}).get("name")
        if name:
            labels.append(f"[{index + 1}] {name}")
        else:
            labels.append(f"[{index + 1}]")
    return " ".join(labels)


def _extract_field_from_text(text: str, field_name: str) -> str:
    for line in text.splitlines():
        if line.startswith(f"{field_name}:"):
            return line.replace(f"{field_name}:", "").strip()
    return ""


def _summarize_long_field(value: str, max_items: int = 6) -> str:
    parts = [part.strip() for part in value.split(",") if part.strip()]
    if len(parts) <= max_items:
        return value
    sample = ", ".join(parts[:max_items])
    return f"{sample}, ... (+{len(parts) - max_items} more)"


def _parse_profile(profile: str) -> Dict[str, str]:
    if not profile:
        return {}
    fields = {}
    for chunk in profile.split(";"):
        if ":" not in chunk:
            continue
        key, value = chunk.split(":", 1)
        key = key.strip().lower()
        value = value.strip()
        if not value:
            continue
        if key in {"height", "weight", "egg", "gender"}:
            fields[key] = value
    return fields


_POKEDEX_ID_CACHE = None


def _format_evolution_line(evolution: str) -> str:
    id_map = _get_pokedex_id_map()
    parts = []
    for label, target_id in _extract_evolution_ids(evolution):
        name = id_map.get(target_id)
        if name:
            parts.append(f"{label} {name} (#{target_id})")
        else:
            parts.append(f"{label} #{target_id}")
    if parts:
        return "; ".join(parts)
    return evolution


def _extract_evolution_ids(evolution: str) -> List[tuple]:
    matches = []
    for label in ("Prev", "Next"):
        prefix = f"{label}:"
        if prefix in evolution:
            segment = evolution.split(prefix, 1)[1]
            token = segment.split(",", 1)[0].strip()
            if token.isdigit():
                matches.append((label.lower() + ":", token))
    return matches


def _get_pokedex_id_map() -> Dict[str, str]:
    global _POKEDEX_ID_CACHE
    if _POKEDEX_ID_CACHE is not None:
        return _POKEDEX_ID_CACHE

    id_map: Dict[str, str] = {}
    data_path = Path(settings.BASE_DIR) / "data" / "pokedex.json"
    if data_path.exists():
        data = json.loads(data_path.read_text(encoding="utf-8"))
        for entry in data:
            entry_id = entry.get("id")
            name = entry.get("name")
            if isinstance(name, dict):
                name = name.get("english") or name.get("en") or name.get("name")
            if entry_id and name:
                id_map[str(entry_id)] = str(name)
    _POKEDEX_ID_CACHE = id_map
    return id_map


def _infer_intent(question: str) -> Dict[str, bool]:
    lowered = question.lower()
    has_stats = any(token in lowered for token in ["stat", "stats", "base", "speed", "attack", "defense"])
    has_abilities = any(token in lowered for token in ["ability", "abilities"])
    has_evolution = any(token in lowered for token in ["evolution", "evolve", "line"])
    has_profile = any(token in lowered for token in ["height", "weight", "egg", "gender", "profile"])
    has_moves = "move" in lowered or "moves" in lowered or "learnset" in lowered
    has_description = any(token in lowered for token in ["describe", "description", "summary", "summarize", "what is"])
    has_identity = lowered.startswith("who is") or lowered.startswith("what is") or "who's" in lowered
    has_image = any(token in lowered for token in ["image", "picture", "sprite", "show me"])
    has_type = "type" in lowered or "advantage" in lowered or "matchup" in lowered
    has_defense = any(token in lowered for token in ["weak", "strong against", "counter", "beats"])
    has_offense = "advantage" in lowered or "effective" in lowered
    has_summary = any(token in lowered for token in ["good", "beginner", "summary", "summarize", "recommend"])
    overview = not any(
        [has_stats, has_abilities, has_evolution, has_profile, has_moves, has_description, has_type, has_image]
    )

    return {
        "stats": has_stats,
        "abilities": has_abilities,
        "evolution": has_evolution,
        "profile": has_profile,
        "moves": has_moves,
        "description": has_description,
        "type_info": has_type or has_defense or has_offense,
        "defensive": has_defense,
        "offensive": has_offense or has_type,
        "summary": has_summary,
        "identity": has_identity,
        "image": has_image,
        "overview": overview,
    }
