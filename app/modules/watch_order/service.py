import json
import ast
import re
import sqlite3
from pathlib import Path
from collections import deque


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DB_PATH = PROJECT_ROOT / "database" / "anime_discovery.db"


# --------------------------------------------------
# DATABASE ACCESS
# --------------------------------------------------

def get_db_connection():
    """Create a read-only connection to the anime catalogue."""
    if not DB_PATH.exists():
        raise FileNotFoundError(f"Anime database not found: {DB_PATH}")

    return sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)

# --------------------------------------------------
# RELATION PARSER
# --------------------------------------------------

def clean_relation_entry(text):
    """Repair Markdown-converted URLs and dictionary separators."""
    if not text:
        return ""

    # Convert Markdown links back to raw URLs
    text = re.sub(
        r'\[([^\]]+)\]\((https?://[^)]+)\)',
        r'\2',
        text
    )

    # Repair missing commas between dictionaries
    text = re.sub(r'}\s*\n\s*{', '}, {', text)

    return text


def parse_relations(raw_relations):
    """
    Parse MAL relation data into a flat list of related anime entries.
    Manga and other non-anime entries are retained here;
    filtering will be handled separately.
    """
    if not raw_relations:
        return []

    try:
        relation_groups = json.loads(raw_relations)
    except (json.JSONDecodeError, TypeError):
        return []

    results = []

    for group in relation_groups:
        relation_type = group.get("relation", "Unknown")
        entry_text = clean_relation_entry(group.get("entry", ""))

        try:
            entries = ast.literal_eval(entry_text)
        except (ValueError, SyntaxError):
            continue

        if isinstance(entries, dict):
            entries = [entries]

        if not isinstance(entries, list):
            continue

        for entry in entries:
            if not isinstance(entry, dict):
                continue

            results.append({
                "relation": relation_type,
                "mal_id": entry.get("mal_id"),
                "name": entry.get("name"),
                "media_type": entry.get("media_type"),
                "type": entry.get("type"),
                "url": entry.get("url")
            })

    return results

# --------------------------------------------------
# ANIME LOOKUP
# --------------------------------------------------

def get_anime_by_id(anime_id):
    """Retrieve one anime record by MAL ID."""
    query = """
        SELECT
            mal_id,
            master_title,
            english_title,
            japanese_title,
            master_type,
            format_group,
            release_year,
            episodes,
            synopsis,
            images,
            relations,
            url
        FROM anime_master
        WHERE mal_id = ?
        LIMIT 1
    """

    with get_db_connection() as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(query, (anime_id,)).fetchone()

    return dict(row) if row else None


def get_anime_by_ids(anime_ids):
    """Retrieve multiple anime records by MAL IDs."""
    anime_ids = list(set(anime_ids))

    if not anime_ids:
        return []

    placeholders = ",".join("?" for _ in anime_ids)

    query = f"""
        SELECT
            mal_id,
            master_title,
            english_title,
            japanese_title,
            master_type,
            format_group,
            release_year,
            episodes,
            synopsis,
            images,
            relations,
            url
        FROM anime_master
        WHERE mal_id IN ({placeholders})
    """

    with get_db_connection() as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(query, anime_ids).fetchall()

    return [dict(row) for row in rows]

# --------------------------------------------------
# MAIN STORY GRAPH
# --------------------------------------------------

MAIN_RELATIONS = {"Prequel", "Sequel"}


# --------------------------------------------------
# MAIN STORY GRAPH — V1
# --------------------------------------------------

MAIN_RELATIONS = {"Prequel", "Sequel"}


def get_main_story_graph(start_id, max_nodes=100):
    """
    Discover connected anime through Prequel/Sequel relations.

    Only valid, titled TV entries are included in the main sequence.
    Specials, OVAs, movies, spin-offs and missing-title records
    are excluded from the main sequence for V1.
    """

    start_id = int(start_id)

    visited = set()
    queue = deque([start_id])
    discovered_ids = []

    while queue and len(visited) < max_nodes:
        current_id = queue.popleft()

        if current_id in visited:
            continue

        visited.add(current_id)
        discovered_ids.append(current_id)

        current_anime = get_anime_by_id(current_id)

        if not current_anime:
            continue

        relations = parse_relations(current_anime.get("relations"))

        for relation in relations:
            if relation.get("relation") not in MAIN_RELATIONS:
                continue

            if relation.get("type") != "anime":
                continue

            related_id = relation.get("mal_id")

            if related_id is None:
                continue

            related_id = int(related_id)

            if related_id not in visited:
                queue.append(related_id)

    anime_records = get_anime_by_ids(discovered_ids)

    # Main sequence eligibility
    anime_records = [
        anime for anime in anime_records
        if anime.get("master_title")
        and anime.get("master_type") == "TV"
    ]

    # Chronological sorting
    anime_records.sort(
        key=lambda anime: (
            anime.get("release_year") is None,
            anime.get("release_year") or 9999,
            anime.get("mal_id")
        )
    )

    return anime_records