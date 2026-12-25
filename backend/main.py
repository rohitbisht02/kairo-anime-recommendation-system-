
"""
KAIRO API
=========

Endpoints
---------
GET  /api/health
GET  /api/anime/search?q=&limit=
GET  /api/anime/{anime_id}
GET  /api/anime/{anime_id}/similar
GET  /api/anime/{anime_id}/synopsis
GET  /api/anime/{anime_id}/watch-order
POST /api/feedback

Services
--------
app/services/database.py
    Anime catalogue access.

app/services/recommender.py
    Similar Anime recommendation service.

app/services/franchise.py
    Watch Order service.

app/services/feedback.py
    Recommendation feedback validation and storage.

The feedback system uses a separate database:
database/kairo_feedback.db

Existing anime discovery and recommendation endpoints remain independent
of the feedback system.
"""

import importlib
import json
import logging
import math
import time
import threading
import urllib.error
import urllib.request

from datetime import date, datetime
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from app.services.database import (
    get_anime_by_id,
    get_catalogue_count,
    search_anime,
)

from app.services.feedback import (
    FeedbackRequest,
    FEEDBACK_REWARDS,
    initialize_feedback_database,
    save_feedback,
)


# ============================================================
# LOGGING
# ============================================================

logger = logging.getLogger("kairo.api")

# Jikan is a public MyAnimeList data API. Cache successful results for a day
# and short-lived misses for 10 minutes; throttle outbound requests to stay
# comfortably below its public rate limit.
_SYNOPSIS_CACHE: dict[int, tuple[float, str]] = {}
_SYNOPSIS_CACHE_LOCK = threading.Lock()
_JIKAN_REQUEST_LOCK = threading.Lock()
_JIKAN_LAST_REQUEST = 0.0


# ============================================================
# FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="KAIRO API",
    description="Anime discovery and recommendation backend",
    version="1.2.0",
)


# ============================================================
# CORS CONFIGURATION
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# STARTUP INITIALIZATION
# ============================================================

@app.on_event("startup")
def initialize_feedback_service():
    """
    Initialize the feedback database when the API starts.
    """

    try:
        initialize_feedback_database()
        logger.info("KAIRO feedback service initialized.")

    except Exception:
        logger.exception("Failed to initialize KAIRO feedback database")
        raise


# ============================================================
# UTILITY: CONVERT DATABASE VALUES INTO JSON-SAFE DATA
# ============================================================

def clean_value(value: Any) -> Any:
    """
    Recursively convert NumPy/pandas/DB values into plain JSON-safe values.
    """

    if value is None or value is pd.NaT:
        return None

    # NumPy scalars -> native Python scalars
    if isinstance(value, np.generic):
        value = value.item()

    # NumPy arrays -> lists
    if isinstance(value, np.ndarray):
        return [clean_value(item) for item in value.tolist()]

    # Missing / non-finite floats
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None

        return value

    # Dates and timestamps
    if isinstance(value, (datetime, date, pd.Timestamp)):
        return value.isoformat()

    # JSON-looking strings
    if isinstance(value, str):
        stripped = value.strip()

        if stripped.startswith("{") or stripped.startswith("["):
            try:
                return clean_value(json.loads(stripped))

            except (json.JSONDecodeError, ValueError):
                pass

        return value

    # Dictionaries
    if isinstance(value, dict):
        return {
            str(key): clean_value(val)
            for key, val in value.items()
        }

    # Lists, tuples and sets
    if isinstance(value, (list, tuple, set)):
        return [
            clean_value(item)
            for item in value
        ]

    return value


def to_records(data: Any) -> Any:
    """
    Turn a DataFrame / Series / dict / list into clean JSON-safe data.
    """

    if data is None:
        return []

    if isinstance(data, pd.DataFrame):
        return clean_value(data.to_dict(orient="records"))

    if isinstance(data, pd.Series):
        return clean_value(data.to_dict())

    return clean_value(data)


def to_record_list(data: Any) -> list:
    """
    Like to_records, but always returns a list of anime objects.
    """

    records = to_records(data)

    if isinstance(records, list):
        return records

    if isinstance(records, dict):
        return [records] if records else []

    return []


def first_record(data: Any) -> Optional[dict]:
    """
    Return a single anime dict from a DataFrame/dict/list result, or None.
    """

    records = to_records(data)

    if isinstance(records, list):
        return records[0] if records else None

    if isinstance(records, dict):
        return records or None

    return None


# ============================================================
# OPTIONAL FEATURE HOOKS
# ============================================================

def load_optional(
    module_path: str,
    func_name: str,
) -> Optional[Callable]:
    """
    Import func_name from module_path if it exists.

    Returns None when the module or function has not been written yet.
    """

    try:
        module = importlib.import_module(module_path)

    except ModuleNotFoundError as exc:

        # Only treat this exact missing module as not-connected.
        # A missing dependency inside an existing module is a real error.

        if exc.name and module_path.startswith(exc.name):
            return None

        logger.exception(
            "Optional module %s failed to import",
            module_path,
        )

        return None

    except Exception:
        logger.exception(
            "Optional module %s failed to import",
            module_path,
        )

        return None

    func = getattr(module, func_name, None)

    return func if callable(func) else None


SIMILAR_HOOK = (
    "app.services.recommender",
    "get_similar_anime",
)

WATCH_ORDER_HOOK = (
    "app.services.franchise",
    "get_watch_order",
)

DISCOVERY_HOOK = (
    "app.services.discovery",
    "search_discovery_anime",
)


def not_connected(feature: str) -> HTTPException:
    return HTTPException(
        status_code=501,
        detail=f"{feature} is not connected on this server yet.",
    )


def require_anime(anime_id: int) -> None:
    """
    Raise 404 if the anime does not exist in the catalogue.
    """

    if first_record(get_anime_by_id(anime_id)) is None:

        raise HTTPException(
            status_code=404,
            detail=f"Anime with ID {anime_id} not found",
        )


# ============================================================
# 1. HEALTH CHECK
# ============================================================

@app.get("/api/health")
def health_check():

    try:
        anime_count = get_catalogue_count()

    except Exception as exc:
        logger.exception("Health check failed")

        raise HTTPException(
            status_code=503,
            detail=f"Database connection failed: {exc}",
        )

    return {
        "status": "healthy",
        "service": "KAIRO API",
        "database": "connected",
        "catalogue_count": clean_value(anime_count),

        "features": {
            "similar": load_optional(*SIMILAR_HOOK) is not None,
            "watch_order": load_optional(*WATCH_ORDER_HOOK) is not None,
            "discovery": load_optional(*DISCOVERY_HOOK) is not None,
            "feedback": True,
        },
    }


# ============================================================
# 2. ANIME SEARCH
# ============================================================

@app.get("/api/anime/search")
def anime_search(
    q: str = Query(
        ...,
        min_length=1,
        description="Anime title",
    ),
    limit: int = Query(
        20,
        ge=1,
        le=50,
    ),
):

    term = q.strip()

    if not term:
        raise HTTPException(
            status_code=422,
            detail="Search query cannot be blank",
        )

    try:
        records = to_record_list(
            search_anime(term, limit=limit)
        )

    except Exception as exc:
        logger.exception(
            "Anime search failed for %r",
            term,
        )

        raise HTTPException(
            status_code=500,
            detail=f"Anime search failed: {exc}",
        )

    return {
        "query": q,
        "count": len(records),
        "results": records,
    }


# ============================================================
# 3. SEMANTIC DISCOVERY
# ============================================================

@app.get("/api/discovery/search")
def discovery_search(
    q: str = Query(
        ...,
        min_length=1,
        description="Natural-language anime discovery query",
    ),
    limit: int = Query(
        10,
        ge=1,
        le=20,
    ),
):
    query = q.strip()

    if not query:
        raise HTTPException(
            status_code=422,
            detail="Discovery query cannot be blank",
        )

    search_discovery = load_optional(*DISCOVERY_HOOK)

    if search_discovery is None:
        raise not_connected("Semantic discovery")

    try:
        records = search_discovery(
            query=query,
            limit=limit,
            candidate_limit=300,
        )

        results = clean_value(records)

    except Exception as exc:
        logger.exception(
            "Semantic discovery failed for query %r",
            query,
        )

        raise HTTPException(
            status_code=500,
            detail=f"Discovery search failed: {exc}",
        )

    return {
        "query": query,
        "count": len(results),
        "results": results,
    }


# ============================================================
# 4. ANIME DETAIL
# ============================================================

@app.get("/api/anime/{anime_id}")
def anime_detail(anime_id: int):

    try:
        anime = first_record(
            get_anime_by_id(anime_id)
        )

    except Exception as exc:
        logger.exception(
            "Anime detail failed for id %s",
            anime_id,
        )

        raise HTTPException(
            status_code=500,
            detail=f"Anime detail retrieval failed: {exc}",
        )

    if anime is None:
        raise HTTPException(
            status_code=404,
            detail=f"Anime with ID {anime_id} not found",
        )

    return anime


# ============================================================
# 4. SYNOPSIS (LOCAL FIRST, JIKAN FALLBACK)
# ============================================================

@app.get("/api/anime/{anime_id}/synopsis")
def anime_synopsis(anime_id: int):
    """Return the catalogue synopsis, or fetch a missing one from Jikan."""
    global _JIKAN_LAST_REQUEST

    try:
        anime = first_record(get_anime_by_id(anime_id))
    except Exception as exc:
        logger.exception("Synopsis catalogue lookup failed for id %s", anime_id)
        raise HTTPException(status_code=500, detail="Synopsis lookup failed.") from exc

    if anime is None:
        raise HTTPException(status_code=404, detail=f"Anime with ID {anime_id} not found")

    local_synopsis = ""
    for key in ("synopsis_raw", "synopsis", "description"):
        value = anime.get(key)
        if value is not None and str(value).strip():
            local_synopsis = str(value).strip()
            break

    if local_synopsis:
        return {"anime_id": anime_id, "synopsis": local_synopsis, "source": "catalogue", "available": True}

    now = time.monotonic()
    with _SYNOPSIS_CACHE_LOCK:
        cached = _SYNOPSIS_CACHE.get(anime_id)
        if cached and now - cached[0] < (86400 if cached[1] else 600):
            return {"anime_id": anime_id, "synopsis": cached[1], "source": "jikan" if cached[1] else "unavailable", "available": bool(cached[1])}

    synopsis = ""
    try:
        # Jikan v4 uses MyAnimeList IDs, which are the IDs used by this catalogue.
        with _JIKAN_REQUEST_LOCK:
            wait_for = 1.05 - (time.monotonic() - _JIKAN_LAST_REQUEST)
            if wait_for > 0:
                time.sleep(wait_for)
            request = urllib.request.Request(
                f"https://api.jikan.moe/v4/anime/{anime_id}/full",
                headers={"User-Agent": "KAIRO-Anime-Discovery/1.0 (synopsis fallback)"},
            )
            with urllib.request.urlopen(request, timeout=7) as response:
                payload = json.loads(response.read().decode("utf-8"))
            _JIKAN_LAST_REQUEST = time.monotonic()
        data = payload.get("data") or {}
        synopsis = str(data.get("synopsis") or "").strip()
    except urllib.error.HTTPError as exc:
        _JIKAN_LAST_REQUEST = time.monotonic()
        logger.warning("Jikan synopsis request returned HTTP %s for MAL id %s", exc.code, anime_id)
    except Exception:
        _JIKAN_LAST_REQUEST = time.monotonic()
        logger.warning("Jikan synopsis fallback failed for MAL id %s", anime_id, exc_info=True)

    with _SYNOPSIS_CACHE_LOCK:
        _SYNOPSIS_CACHE[anime_id] = (time.monotonic(), synopsis)

    return {
        "anime_id": anime_id,
        "synopsis": synopsis,
        "source": "jikan" if synopsis else "unavailable",
        "available": bool(synopsis),
    }


# ============================================================
# 5. SIMILAR ANIME
# ============================================================

@app.get("/api/anime/{anime_id}/similar")
def anime_similar(
    anime_id: int,
    limit: int = Query(
        12,
        ge=1,
        le=30,
    ),
):

    get_similar = load_optional(*SIMILAR_HOOK)

    if get_similar is None:
        raise not_connected("Similar anime")

    try:
        require_anime(anime_id)

        records = to_record_list(
            get_similar(anime_id, limit)
        )

    except HTTPException:
        raise

    except Exception as exc:
        logger.exception(
            "Similar anime failed for id %s",
            anime_id,
        )

        raise HTTPException(
            status_code=500,
            detail=f"Similar anime lookup failed: {exc}",
        )

    return {
        "anime_id": anime_id,
        "count": len(records),
        "results": records,
    }


# ============================================================
# 6. WATCH ORDER
# ============================================================

@app.get("/api/anime/{anime_id}/watch-order")
def anime_watch_order(anime_id: int):

    get_order = load_optional(*WATCH_ORDER_HOOK)

    if get_order is None:
        raise not_connected("Watch order")

    try:
        require_anime(anime_id)

        records = to_record_list(
            get_order(anime_id)
        )

    except HTTPException:
        raise

    except Exception as exc:
        logger.exception(
            "Watch order failed for id %s",
            anime_id,
        )

        raise HTTPException(
            status_code=500,
            detail=f"Watch order lookup failed: {exc}",
        )

    return {
        "anime_id": anime_id,
        "count": len(records),
        "results": records,
    }


# ============================================================
# 7. RECOMMENDATION FEEDBACK
# ============================================================

@app.post("/api/feedback")
def submit_feedback(feedback: FeedbackRequest):
    """
    Store user feedback for a recommendation.

    The client submits:
        - user_id
        - session_id
        - source_anime_id
        - recommended_anime_id
        - feedback_type
        - reason_codes
        - explanation
        - recommendation_rank
        - model_version

    The backend:
        - validates the request through FeedbackRequest
        - checks that both anime exist
        - assigns the reward server-side
        - stores the feedback in kairo_feedback.db

    The client cannot submit or override the reward.
    """

    try:

        # ----------------------------------------------------
        # Verify source anime exists
        # ----------------------------------------------------

        require_anime(feedback.source_anime_id)

        # ----------------------------------------------------
        # Verify recommended anime exists
        # ----------------------------------------------------

        require_anime(feedback.recommended_anime_id)

        # ----------------------------------------------------
        # Save feedback
        # Reward is assigned inside the feedback service.
        # ----------------------------------------------------

        feedback_id = save_feedback(feedback)

        reward = FEEDBACK_REWARDS[
            feedback.feedback_type
        ]

        logger.info(
            "Feedback saved: ID=%s, type=%s, reward=%s",
            feedback_id,
            feedback.feedback_type,
            reward,
        )

        return {
            "success": True,
            "feedback_id": feedback_id,
            "feedback_type": feedback.feedback_type,
            "reward": reward,
            "message": "Feedback recorded successfully.",
        }

    except HTTPException:
        raise

    except Exception:
        logger.exception(
            "Failed to save recommendation feedback"
        )

        raise HTTPException(
            status_code=500,
            detail="Failed to save recommendation feedback.",
        )
