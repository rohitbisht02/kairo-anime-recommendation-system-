"""
Franchise graph service.

Loads AniList relationship checkpoints, normalizes their schemas,
and enriches graph entries from the local MAL catalogue.

This is a franchise explorer, not a guaranteed chronological watch order.
"""

import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHECKPOINT_DIR = (
    PROJECT_ROOT
    / "checkpoints"
    / "watch_order_v1"
    / "graph_checkpoints"
)

CHECKPOINT_FILES = {
    21: "one_piece_first_level_v1.json",
    5114: "fullmetal_alchemist__brotherhood_depth1_v1.json",
    9253: "steinsgate_depth1_v1.json",
}


def load_checkpoint(anilist_id):
    """Load a franchise checkpoint for an AniList root ID."""

    filename = CHECKPOINT_FILES.get(int(anilist_id))

    if filename is None:
        return None

    path = CHECKPOINT_DIR / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Franchise checkpoint not found: {path}"
        )

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def normalize_checkpoint(data):
    """
    Normalize checkpoint node storage and root ID differences.

    Supports:
    - nodes stored as a list or dictionary
    - root_anilist_id or root_id
    - edge targets missing from the stored node collection
    """

    if not isinstance(data, dict):
        raise ValueError("Checkpoint must be a dictionary.")

    root_id = data.get(
        "root_anilist_id",
        data.get("root_id")
    )

    if root_id is None:
        raise ValueError("Checkpoint has no root AniList ID.")

    raw_nodes = data.get("nodes", [])

    if isinstance(raw_nodes, dict):
        node_values = list(raw_nodes.values())
    elif isinstance(raw_nodes, list):
        node_values = raw_nodes
    else:
        raise ValueError("Unsupported checkpoint node structure.")

    nodes = {}

    for node in node_values:
        if not isinstance(node, dict):
            continue

        anilist_id = node.get("anilist_id")

        if anilist_id is None:
            continue

        nodes[int(anilist_id)] = dict(node)

    edges = []

    for raw_edge in data.get("edges", []):
        if not isinstance(raw_edge, dict):
            continue

        source_id = raw_edge.get("source_anilist_id")
        target_id = raw_edge.get("target_anilist_id")

        if source_id is None or target_id is None:
            continue

        source_id = int(source_id)
        target_id = int(target_id)

        # Reconstruct boundary targets from edge metadata.
        if target_id not in nodes:
            nodes[target_id] = {
                "anilist_id": target_id,
                "mal_id": raw_edge.get("target_mal_id"),
                "title": raw_edge.get("target_title"),
                "type": raw_edge.get("target_type"),
                "format": raw_edge.get("target_format"),
                "year": raw_edge.get("target_year"),
                "depth": None,
                "fetch_status": "BOUNDARY",
            }

        edges.append({
            "source_anilist_id": source_id,
            "target_anilist_id": target_id,
            "relation_type": raw_edge.get("relation_type"),
        })

    return {
        "checkpoint_name": data.get("checkpoint_name"),
        "root_anilist_id": int(root_id),
        "nodes": nodes,
        "edges": edges,
    }


def enrich_nodes_with_catalogue(nodes):
    """
    Enrich normalized graph nodes with local catalogue metadata.

    AniList remains the relationship source.
    The local MAL catalogue is the display metadata source.
    """

    from app.modules.watch_order.service import get_anime_by_ids

    mal_ids = {
        int(node["mal_id"])
        for node in nodes.values()
        if node.get("mal_id") is not None
    }

    catalogue_records = get_anime_by_ids(mal_ids)

    catalogue = {
        int(record["mal_id"]): record
        for record in catalogue_records
    }

    enriched = []

    for anilist_id, node in nodes.items():
        mal_id = node.get("mal_id")

        record = (
            catalogue.get(int(mal_id))
            if mal_id is not None
            else None
        )

        enriched.append({
            "anilist_id": int(anilist_id),
            "id": int(mal_id) if mal_id is not None else None,
            "title": (
                record.get("master_title")
                if record else node.get("title")
            ),
            "format": (
                record.get("format_group")
                if record else node.get("format")
            ),
            "year": (
                record.get("release_year")
                if record else node.get("year")
            ),
            "episodes": (
                record.get("episodes")
                if record else node.get("episodes")
            ),
            "catalogue_match": record is not None,
            "depth": node.get("depth"),
        })

    return enriched


def get_watch_order(anime_id):
    """
    Return selected anime and its directly connected franchise entries.

    Relationships are relative to the selected anime.
    This is a franchise explorer, not a canonical watch order.
    """

    anime_id = int(anime_id)

    inverse_relations = {
        "SEQUEL": "PREQUEL",
        "PREQUEL": "SEQUEL",
        "SIDE_STORY": "SIDE_STORY",
        "SPIN_OFF": "SPIN_OFF",
    }

    for root_anilist_id in CHECKPOINT_FILES:
        normalized = normalize_checkpoint(
            load_checkpoint(root_anilist_id)
        )

        nodes = normalized["nodes"]
        edges = normalized["edges"]

        selected_anilist_id = next(
            (
                anilist_id
                for anilist_id, node in nodes.items()
                if node.get("mal_id") is not None
                and int(node["mal_id"]) == anime_id
            ),
            None,
        )

        if selected_anilist_id is None:
            continue

        enriched = enrich_nodes_with_catalogue(nodes)

        enriched_by_anilist = {
            item["anilist_id"]: item
            for item in enriched
        }

        results = [{
            **enriched_by_anilist[selected_anilist_id],
            "relation": "SELECTED",
        }]

        related = {}

        for edge in edges:
            source_id = edge["source_anilist_id"]
            target_id = edge["target_anilist_id"]
            relation = edge["relation_type"]

            if source_id == selected_anilist_id:
                neighbour_id = target_id
                neighbour_relation = relation

            elif target_id == selected_anilist_id:
                neighbour_id = source_id
                neighbour_relation = inverse_relations.get(
                    relation, relation
                )

            else:
                continue

            if neighbour_id == selected_anilist_id:
                continue

            if neighbour_id not in enriched_by_anilist:
                continue

            if neighbour_id not in related:
                related[neighbour_id] = {
                    **enriched_by_anilist[neighbour_id],
                    "relation": neighbour_relation,
                }

        results.extend(related.values())
        return results

    return []
