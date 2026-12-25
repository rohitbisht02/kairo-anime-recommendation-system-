from functools import lru_cache
from pathlib import Path

from app.modules.discovery.semantic_service import SemanticDiscoveryService


@lru_cache(maxsize=1)
def _get_discovery_service():
    """
    Load the semantic Discovery service once per backend process.
    """

    project_root = Path(__file__).resolve().parents[2]

    service = SemanticDiscoveryService(project_root)
    service.load()

    return service


def search_discovery_anime(
    query: str,
    limit: int = 10,
    candidate_limit: int = 300,
):
    """
    Adapter consumed by backend/main.py.

    Uses semantic synopsis retrieval with narrative-aware reranking.
    Hentai is excluded and reduced-confidence synopsis records are allowed.
    """

    return _get_discovery_service().search(
        query=query,
        limit=int(limit),
        include_reduced_confidence=True,
        include_hentai=False,
        candidate_limit=int(candidate_limit),
    )
