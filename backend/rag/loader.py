import csv
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List


POKEMON_KEYS = [
    "species",
    "type",
    "types",
    "category",
    "classification",
    "flavor_text",
    "description",
    "abilities",
    "moves",
    "habitat",
    "generation",
    "height",
    "weight",
    "stats",
    "egg_groups",
    "evolution",
    "base",
    "profile",
]

TYPE_KEYS = [
    "effective",
    "ineffective",
    "no_effect",
]

MOVE_KEYS = [
    "type",
    "category",
    "power",
    "accuracy",
    "pp",
]

ITEM_KEYS = [
    "type",
    "description",
]


def load_records(data_path: str) -> List[Dict[str, Any]]:
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {data_path}")

    if path.suffix.lower() in {".jsonl", ".ndjson"}:
        return _load_json_lines(path)
    if path.suffix.lower() == ".json":
        return _load_json(path)
    if path.suffix.lower() in {".csv", ".tsv"}:
        return _load_csv(path)

    raise ValueError("Unsupported dataset format. Use JSON, JSONL, or CSV.")


def build_documents(records: Iterable[Dict[str, Any]], source_name: str, kind: str) -> List[Dict[str, Any]]:
    documents = []
    for index, record in enumerate(records):
        name = _pick_name(record, index)
        doc_id = f"{kind}-{_pick_id(record, index)}"
        text = _record_to_text(record, name, kind)
        metadata = {
            "name": name,
            "source": source_name,
            "kind": kind,
        }
        if kind == "pokemon":
            metadata["types"] = ", ".join(_extract_types(record))
            if "abilities" in record and record["abilities"]:
                metadata["abilities"] = stringify_value(record["abilities"])
            if "base" in record and record["base"]:
                metadata["base"] = stringify_value(record["base"])
            if "evolution" in record and record["evolution"]:
                metadata["evolution"] = stringify_value(record["evolution"])
            if "description" in record and record["description"]:
                metadata["description"] = str(record["description"])
            if "species" in record and record["species"]:
                metadata["species"] = str(record["species"])
            if "profile" in record and record["profile"]:
                profile = record["profile"]
                if isinstance(profile, dict):
                    height = profile.get("height")
                    weight = profile.get("weight")
                    egg = profile.get("egg")
                    gender = profile.get("gender")
                    ability = profile.get("ability")
                    if height:
                        metadata["height"] = str(height)
                    if weight:
                        metadata["weight"] = str(weight)
                    if egg:
                        metadata["egg_groups"] = stringify_value(egg)
                    if gender:
                        metadata["gender"] = str(gender)
                    if not metadata.get("abilities") and ability:
                        metadata["abilities"] = stringify_value(ability)
            if "image" in record and record["image"]:
                image = record["image"]
                if isinstance(image, dict):
                    if image.get("thumbnail"):
                        metadata["image_thumbnail"] = str(image["thumbnail"])
                    if image.get("sprite"):
                        metadata["image_sprite"] = str(image["sprite"])
                    if image.get("hires"):
                        metadata["image_hires"] = str(image["hires"])
        if kind == "type":
            metadata["effective"] = ", ".join(record.get("effective", []) or [])
            metadata["ineffective"] = ", ".join(record.get("ineffective", []) or [])
            metadata["no_effect"] = ", ".join(record.get("no_effect", []) or [])
        if kind == "move":
            metadata["move_type"] = record.get("type")
            metadata["category"] = record.get("category")
            metadata["power"] = record.get("power")
            metadata["accuracy"] = record.get("accuracy")
            metadata["pp"] = record.get("pp")
        if kind == "item":
            metadata["item_type"] = record.get("type")
            metadata["description"] = record.get("description")
        documents.append({"id": doc_id, "text": text, "metadata": metadata})
    return documents


def get_record_name(record: Dict[str, Any], index: int) -> str:
    return _pick_name(record, index)


def _load_json_lines(path: Path) -> List[Dict[str, Any]]:
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def _load_json(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        if "data" in data and isinstance(data["data"], list):
            return data["data"]
        return [data]
    raise ValueError("Unsupported JSON format for dataset.")


def _load_csv(path: Path) -> List[Dict[str, Any]]:
    records = []
    delimiter = "," if path.suffix.lower() == ".csv" else "\t"
    with path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        for row in reader:
            records.append(row)
    return records


def _record_to_text(record: Dict[str, Any], name: str, kind: str) -> str:
    used_keys = set()
    lines = [f"Name: {name}"]

    if "name" in record and isinstance(record["name"], dict):
        lines.append(f"Names: {stringify_value(record['name'])}")
        used_keys.add("name")

    preferred = _preferred_keys_for_kind(kind)
    for key in preferred:
        if key in record and record[key] not in (None, ""):
            lines.append(f"{_title_case(key)}: {stringify_value(record[key])}")
            used_keys.add(key)

    for key, value in record.items():
        if key in used_keys or value in (None, ""):
            continue
        lines.append(f"{_title_case(key)}: {stringify_value(value)}")

    return "\n".join(lines)


def stringify_value(value: Any) -> str:
    if isinstance(value, list):
        return ", ".join(stringify_value(item) for item in value)
    if isinstance(value, dict):
        return "; ".join(f"{_title_case(key)}: {stringify_value(val)}" for key, val in value.items())
    return str(value)


def _pick_name(record: Dict[str, Any], index: int) -> str:
    for key in ("name", "pokemon", "species", "title", "ename", "english"):
        if key in record and record[key]:
            value = record[key]
            if isinstance(value, dict):
                for subkey in ("english", "en", "name"):
                    if subkey in value and value[subkey]:
                        return str(value[subkey])
                return stringify_value(value)
            return str(value)
    return f"Pokemon {index + 1}"


def _pick_id(record: Dict[str, Any], index: int) -> str:
    for key in ("id", "dex", "number", "pokemon_id"):
        if key in record and record[key] not in (None, ""):
            return f"poke-{record[key]}"
    return f"poke-{index + 1}"


def _title_case(text: str) -> str:
    return text.replace("_", " ").replace("-", " ").title()


def _preferred_keys_for_kind(kind: str) -> List[str]:
    if kind == "type":
        return TYPE_KEYS
    if kind == "move":
        return MOVE_KEYS
    if kind == "item":
        return ITEM_KEYS
    return POKEMON_KEYS


def _extract_types(record: Dict[str, Any]) -> List[str]:
    if "type" in record and record["type"]:
        if isinstance(record["type"], list):
            return [str(item) for item in record["type"]]
        return [str(record["type"])]
    if "types" in record and record["types"]:
        if isinstance(record["types"], list):
            return [str(item) for item in record["types"]]
        return [str(record["types"])]
    return []
