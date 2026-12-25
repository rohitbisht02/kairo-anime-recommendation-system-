from functools import lru_cache
from pathlib import Path

from app.modules.similar_anime.service import SimilarAnimeService


@lru_cache(maxsize=1)
def _get_similar_anime_service():
    """
    Load the Similar Anime model once per backend process.
    """

    project_root = Path(__file__).resolve().parents[2]

    service = SimilarAnimeService(project_root)
    service.load()

    return service


def get_similar_anime(anime_id: int, limit: int = 10):
    """
    Adapter consumed by backend/main.py.

    Returns a list of anime dictionaries. Each dictionary
    preserves the existing catalogue metadata fields and
    adds the Similar Anime V1 ranking scores.
    """

    return _get_similar_anime_service().recommend(
        anime_id=int(anime_id),
        limit=int(limit)
    )
