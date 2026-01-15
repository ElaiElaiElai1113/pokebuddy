from dataclasses import dataclass
import json
import math
import os
import re
import time
from typing import Dict, List, Optional, Tuple

from rapidfuzz import fuzz

import chromadb
from chromadb.config import Settings
from django.conf import settings

from pathlib import Path

from rag.loader import build_documents, get_record_name, load_records


@dataclass
class RetrievalResult:
    documents: List[str]
    metadatas: List[Dict]
    distances: List[float]


def get_embedding_function():
    try:
        from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
    except ImportError as exc:
        raise ImportError(
            "SentenceTransformerEmbeddingFunction is unavailable. Install sentence-transformers."
        ) from exc

    return SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")


def get_client() -> chromadb.PersistentClient:
    return chromadb.PersistentClient(path=settings.POKEBUDDY_CHROMA_PATH, settings=Settings(allow_reset=True))


def get_collection():
    client = get_client()
    return client.get_or_create_collection(
        name=settings.POKEBUDDY_COLLECTION,
        embedding_function=get_embedding_function(),
        metadata={"hnsw:space": "cosine"},
    )


def ingest_dataset() -> int:
    documents = []
    for path in _get_dataset_paths():
        records = load_records(path)
        source_name = Path(path).name
        kind = _infer_kind_from_name(source_name)
        documents.extend(build_documents(records, source_name=source_name, kind=kind))
    collection = get_collection()

    ids, texts, metadatas = [], [], []
    for doc in documents:
        for chunk_index, chunk in enumerate(chunk_text(doc["text"])):
            ids.append(f"{doc['id']}-{chunk_index}")
            texts.append(chunk)
            metadatas.append({
                **doc["metadata"],
                "source": doc["metadata"].get("source", "purukitto"),
                "chunk": chunk_index,
                "doc_id": doc["id"],
            })

    if ids:
        collection.upsert(ids=ids, documents=texts, metadatas=metadatas)
    return len(ids)


_QUERY_CACHE: Dict[Tuple[str, Optional[str], int], Tuple[float, RetrievalResult]] = {}
_QUERY_CACHE_TTL = 180
_QUERY_CACHE_LIMIT = 200


def query_collection(question: str, top_k: Optional[int] = None, focus_name: Optional[str] = None) -> RetrievalResult:
    resolved_top_k = top_k or _default_top_k(question)
    cache_key = (question.strip().lower(), focus_name.lower() if focus_name else None, resolved_top_k)
    cached = _get_cached_query(cache_key)
    if cached:
        return cached

    collection = get_collection()
    filtered_results = _query_with_name_filter(collection, question, resolved_top_k, focus_name=focus_name)
    results = filtered_results or collection.query(query_texts=[question], n_results=resolved_top_k)
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    documents, metadatas, distances = _rerank(question, documents, metadatas, distances)
    documents, metadatas, distances = _maybe_expand_with_type_docs(
        collection, documents, metadatas, distances, resolved_top_k
    )
    result = RetrievalResult(documents=documents, metadatas=metadatas, distances=distances)
    _set_cached_query(cache_key, result)
    return result


def _get_cached_query(cache_key):
    now = time.time()
    cached = _QUERY_CACHE.get(cache_key)
    if not cached:
        return None
    timestamp, result = cached
    if now - timestamp > _QUERY_CACHE_TTL:
        _QUERY_CACHE.pop(cache_key, None)
        return None
    return result


def _set_cached_query(cache_key, result: RetrievalResult) -> None:
    if len(_QUERY_CACHE) >= _QUERY_CACHE_LIMIT:
        oldest_key = next(iter(_QUERY_CACHE))
        _QUERY_CACHE.pop(oldest_key, None)
    _QUERY_CACHE[cache_key] = (time.time(), result)


_NAME_CACHE = None


def _query_with_name_filter(collection, question: str, top_k: int, focus_name: Optional[str] = None):
    if focus_name:
        preferred_kinds = _preferred_kinds(question)
        results = collection.query(
            query_texts=[focus_name],
            n_results=top_k,
            where={"$and": [{"name": focus_name}, {"kind": preferred_kinds[0]}]},
        )
        if results.get("documents", [[]])[0]:
            return results

    candidates = _extract_name_candidates(question)
    preferred_kinds = _preferred_kinds(question)
    if len(candidates) > 1:
        merged = {"documents": [[]], "metadatas": [[]], "distances": [[]]}
        for candidate, kinds in candidates[:3]:
            for kind in _pick_kinds(kinds, preferred_kinds):
                results = collection.query(
                    query_texts=[candidate],
                    n_results=1,
                    where={"$and": [{"name": candidate}, {"kind": kind}]},
                )
                merged["documents"][0].extend(results.get("documents", [[]])[0])
                merged["metadatas"][0].extend(results.get("metadatas", [[]])[0])
                merged["distances"][0].extend(results.get("distances", [[]])[0])
        if merged["documents"][0]:
            return merged

    for candidate, kinds in candidates:
        for kind in _pick_kinds(kinds, preferred_kinds):
            results = collection.query(
                query_texts=[question],
                n_results=top_k,
                where={"$and": [{"name": candidate}, {"kind": kind}]},
            )
            if results.get("documents", [[]])[0]:
                return results
    return None


def find_name_candidates(question: str) -> List[str]:
    normalized = _normalize_text(question)
    compact = _normalize_compact(question)
    candidates = _extract_name_candidates(normalized)
    if not candidates and compact:
        candidates = _compact_name_candidates(compact)
    return [candidate for candidate, _kinds in candidates]


def _extract_name_candidates(question: str) -> List[Tuple[str, List[str]]]:
    name_map = _get_name_map()
    normalized_question = question
    matches = []
    for key, value in name_map.items():
        if f" {key} " in normalized_question:
            matches.append(value)
    matches.sort(key=lambda item: len(item[0]), reverse=True)
    if matches:
        return matches
    fuzzy = _fuzzy_name_candidates(normalized_question, name_map)
    return fuzzy
    return matches


def _get_name_map() -> Dict[str, Tuple[str, List[str]]]:
    global _NAME_CACHE
    if _NAME_CACHE is not None:
        return _NAME_CACHE

    name_map: Dict[str, Tuple[str, List[str]]] = {}
    common_misspellings = {
        "pikachuu": "pikachu",
        "charzard": "charizard",
        "charizardd": "charizard",
        "squirtel": "squirtle",
        "bulbasor": "bulbasaur",
    }

    for path in _get_dataset_paths():
        records = load_records(path)
        kind = _infer_kind_from_name(Path(path).name)
        for index, record in enumerate(records):
            name = get_record_name(record, index)
            normalized = _normalize_text(name).strip()
            if not normalized:
                continue
            if normalized in name_map:
                existing_name, kinds = name_map[normalized]
                if kind not in kinds:
                    kinds.append(kind)
                name_map[normalized] = (existing_name, kinds)
            else:
                name_map[normalized] = (name, [kind])

    for wrong, correct in common_misspellings.items():
        normalized_wrong = _normalize_text(wrong).strip()
        normalized_correct = _normalize_text(correct).strip()
        if normalized_correct in name_map:
            name_map[normalized_wrong] = name_map[normalized_correct]
    _NAME_CACHE = name_map
    return name_map


def _fuzzy_name_candidates(question: str, name_map: Dict[str, Tuple[str, List[str]]]) -> List[Tuple[str, List[str]]]:
    tokens = [token for token in question.split() if len(token) >= 4]
    if not tokens:
        return []
    keys = list(name_map.keys())
    matches = []
    for token in tokens:
        for key in keys:
            if fuzz.ratio(token, key) >= 90 or fuzz.partial_ratio(token, key) >= 92:
                matches.append(name_map[key])
    matches.sort(key=lambda item: len(item[0]), reverse=True)
    return matches


def _compact_name_candidates(compact_query: str) -> List[Tuple[str, List[str]]]:
    name_map = _get_name_map()
    matches = []
    for key, value in name_map.items():
        if _normalize_compact(key) in compact_query:
            matches.append(value)
    matches.sort(key=lambda item: len(item[0]), reverse=True)
    return matches


def _get_dataset_paths() -> List[str]:
    env_paths = os.environ.get("POKEBUDDY_DATA_PATHS", "")
    if env_paths.strip():
        return [path.strip() for path in env_paths.split(",") if path.strip()]
    data_dir = Path(settings.BASE_DIR) / "data"
    if data_dir.exists():
        json_files = sorted(str(path) for path in data_dir.glob("*.json"))
        if json_files:
            return json_files
    return [settings.POKEBUDDY_DATA_PATH]


def _infer_kind_from_name(filename: str) -> str:
    name = filename.lower()
    if "type" in name:
        return "type"
    if "move" in name:
        return "move"
    if "item" in name:
        return "item"
    return "pokemon"


def _maybe_expand_with_type_docs(collection, documents, metadatas, distances, top_k: int):
    if not metadatas:
        return documents, metadatas, distances

    type_matchups = _get_type_matchups()
    for index, meta in enumerate(metadatas):
        if meta.get("kind") == "type":
            metadatas[index] = {**meta, "weak_to": ", ".join(type_matchups.get(meta.get("name", ""), []))}

    seen_names = {meta.get("name") for meta in metadatas}
    for meta in metadatas:
        if meta.get("kind") != "pokemon":
            continue
        for poke_type in _split_types(meta.get("types")):
            if poke_type in seen_names:
                continue
            extra = collection.query(
                query_texts=[poke_type],
                n_results=1,
                where={"$and": [{"name": poke_type}, {"kind": "type"}]},
            )
            extra_docs = extra.get("documents", [[]])[0]
            extra_meta = extra.get("metadatas", [[]])[0]
            extra_dist = extra.get("distances", [[]])[0]
            for doc, meta_item, dist in zip(extra_docs, extra_meta, extra_dist):
                meta_item = {**meta_item}
                meta_item["weak_to"] = ", ".join(type_matchups.get(meta_item.get("name", ""), []))
                documents.append(doc)
                metadatas.append(meta_item)
                distances.append(dist)
                seen_names.add(meta_item.get("name"))
        if len(documents) >= top_k + 2:
            break

    return documents, metadatas, distances


_TYPE_MATCHUP_CACHE = None


def _normalize_text(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9\\s]", " ", value.lower())
    cleaned = re.sub(r"\\s+", " ", cleaned).strip()
    return f" {cleaned} "


def _normalize_compact(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]", "", value.lower())
    return cleaned


def _preferred_kinds(question: str) -> List[str]:
    lowered = question.lower()
    if any(token in lowered for token in ["evolution", "evolve", "line", "starter"]):
        return ["pokemon"]
    if any(token in lowered for token in ["move", "moves", "learnset"]):
        return ["move"]
    if any(token in lowered for token in ["item", "items", "held"]):
        return ["item"]
    if any(token in lowered for token in ["type", "matchup", "weak", "strong against", "counter", "beats"]):
        return ["type", "pokemon"]
    return ["pokemon", "type", "move", "item"]


def _pick_kinds(available: List[str], preferred: List[str]) -> List[str]:
    return [kind for kind in preferred if kind in available]


def _get_type_matchups() -> Dict[str, List[str]]:
    global _TYPE_MATCHUP_CACHE
    if _TYPE_MATCHUP_CACHE is not None:
        return _TYPE_MATCHUP_CACHE

    matchups: Dict[str, List[str]] = {}
    data_path = Path(settings.BASE_DIR) / "data" / "types.json"
    if data_path.exists():
        data = json.loads(data_path.read_text(encoding="utf-8"))
        for entry in data:
            target = entry.get("english") or entry.get("name")
            if not target:
                continue
            matchups.setdefault(target, [])
            for effective_type in entry.get("effective", []) or []:
                matchups.setdefault(effective_type, [])
                matchups[effective_type].append(target)
    _TYPE_MATCHUP_CACHE = matchups
    return matchups


def _default_top_k(question: str) -> int:
    lowered = question.lower()
    if "compare" in lowered or " vs " in lowered or "versus" in lowered:
        return 6
    if "move" in lowered or "moves" in lowered or "learnset" in lowered:
        return 6
    if "summary" in lowered or "summarize" in lowered or "overview" in lowered:
        return 5
    return 4


def _rerank(question: str, documents, metadatas, distances):
    if not documents:
        return documents, metadatas, distances
    bm25_scores = _bm25_scores(question, documents)
    dist_scores = _normalize_distances(distances, len(documents))
    combined = []
    for index, bm25_score in enumerate(bm25_scores):
        dist_score = dist_scores[index] if dist_scores else 0.0
        combined.append((index, 0.7 * bm25_score + 0.3 * dist_score))
    combined.sort(key=lambda item: item[1], reverse=True)
    ranked_docs = [documents[index] for index, _score in combined]
    ranked_meta = [metadatas[index] for index, _score in combined]
    ranked_dist = [distances[index] for index, _score in combined] if distances else []
    return ranked_docs, ranked_meta, ranked_dist


def _normalize_distances(distances, count: int) -> List[float]:
    if not distances or len(distances) != count:
        return []
    min_d = min(distances)
    max_d = max(distances)
    if max_d == min_d:
        return [1.0 for _ in distances]
    return [1.0 - (d - min_d) / (max_d - min_d) for d in distances]


def _bm25_scores(question: str, documents: List[str]) -> List[float]:
    tokens = [_tokenize(question)]
    doc_tokens = [_tokenize(doc) for doc in documents]
    doc_lengths = [len(tokens) for tokens in doc_tokens]
    avg_len = sum(doc_lengths) / len(doc_lengths) if doc_lengths else 1.0
    idf = _compute_idf(doc_tokens)

    k1 = 1.2
    b = 0.75
    scores = []
    query_terms = tokens[0]
    for doc_index, doc in enumerate(doc_tokens):
        score = 0.0
        doc_len = doc_lengths[doc_index] or 1
        frequencies = _term_frequencies(doc)
        for term in query_terms:
            if term not in frequencies:
                continue
            term_freq = frequencies[term]
            denom = term_freq + k1 * (1 - b + b * (doc_len / avg_len))
            score += idf.get(term, 0.0) * (term_freq * (k1 + 1) / denom)
        scores.append(score)
    max_score = max(scores) if scores else 1.0
    return [score / max_score if max_score else 0.0 for score in scores]


def _compute_idf(doc_tokens: List[List[str]]) -> Dict[str, float]:
    doc_count = len(doc_tokens)
    term_docs: Dict[str, int] = {}
    for tokens in doc_tokens:
        for token in set(tokens):
            term_docs[token] = term_docs.get(token, 0) + 1
    idf = {}
    for term, count in term_docs.items():
        idf[term] = math.log(1 + (doc_count - count + 0.5) / (count + 0.5))
    return idf


def _term_frequencies(tokens: List[str]) -> Dict[str, int]:
    frequencies: Dict[str, int] = {}
    for token in tokens:
        frequencies[token] = frequencies.get(token, 0) + 1
    return frequencies


def _tokenize(text: str) -> List[str]:
    cleaned = re.sub(r"[^a-zA-Z0-9\\s]", " ", text.lower())
    return [token for token in cleaned.split() if token]


def _split_types(value):
    if not value:
        return []
    if isinstance(value, list):
        return [str(item) for item in value if item]
    return [item.strip() for item in str(value).split(",") if item.strip()]


def chunk_text(text: str, max_chars: int = 900, overlap: int = 120) -> List[str]:
    if len(text) <= max_chars:
        return [text]

    chunks: List[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        chunk = text[start:end]
        chunks.append(chunk)
        if end == len(text):
            break
        start = end - overlap
    return chunks
