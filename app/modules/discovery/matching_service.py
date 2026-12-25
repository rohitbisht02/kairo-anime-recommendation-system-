
import json
import math
import re
import sqlite3
import time

from collections import defaultdict
from pathlib import Path


class DiscoveryMatchingService:

    ROLE_WEIGHTS = {
        "primary": 3.0,
        "supporting": 2.0,
    }

    FIELD_WEIGHTS = {
        "master_genres_normalized": 1.00,
        "genres": 1.00,
        "master_themes_normalized": 1.00,
        "themes": 1.00,
        "subgenres": 0.75,
        "offline_genres": 0.35,
    }

    APPROVED_ALIASES = {
        "sci fi": "science fiction",
        "super power": "superpowers",
        "alien": "aliens",
        "dragon": "dragons",
        "demon": "demons",
        "school clubs": "school club",
        "idol": "idols",
        "cross dressing": "crossdressing",
        "robot": "robots",
    }

    SELECT_FIELDS = """
        mal_id,
        master_title,
        title,
        synopsis_raw,
        synopsis,
        score,
        popularity,
        release_year,
        year,
        image_url,
        mal_url,
        master_genres_normalized,
        master_themes_normalized,
        genres,
        themes,
        subgenres,
        offline_genres
    """

    def __init__(self, db_path):

        self.db_path = Path(db_path).expanduser().resolve()

        self._catalogue = None
        self._postings = None
        self._tag_idf = None

        self.index_build_seconds = None
        self.index_size = 0
        self.unique_tag_count = 0

    # --------------------------------------------------
    # 1. NORMALIZATION
    # --------------------------------------------------

    def _normalize(self, value):

        if value is None:
            return ""

        value = str(value).lower()
        value = value.replace("&", " and ")

        value = re.sub(r"[^a-z0-9]+", " ", value)

        return re.sub(r"\s+", " ", value).strip()

    def _canonicalize(self, value):

        normalized = self._normalize(value)

        return self.APPROVED_ALIASES.get(
            normalized,
            normalized
        )

    # --------------------------------------------------
    # 2. DATABASE VALUE PARSING
    # --------------------------------------------------

    def _parse_values(self, value):

        if value is None:
            return []

        if isinstance(value, list):
            parsed = value
        else:
            try:
                parsed = json.loads(str(value))
            except (json.JSONDecodeError, TypeError):
                return []

        if not isinstance(parsed, list):
            return []

        results = []

        for item in parsed:

            if isinstance(item, dict):
                item = (
                    item.get("name")
                    or item.get("tag")
                    or item.get("title")
                )

            if not isinstance(item, str):
                continue

            tag = self._canonicalize(item)

            if tag:
                results.append(tag)

        return list(dict.fromkeys(results))

    # --------------------------------------------------
    # 3. CATALOGUE INDEX CONSTRUCTION
    # --------------------------------------------------

    def _load_catalogue(self):

        if self._catalogue is not None:
            return

        start_time = time.time()

        if not self.db_path.exists():
            raise FileNotFoundError(
                f"Anime database not found: {self.db_path}"
            )

        database_uri = self.db_path.as_uri() + "?mode=ro"

        conn = sqlite3.connect(
            database_uri,
            uri=True
        )

        conn.row_factory = sqlite3.Row

        catalogue = []
        postings = defaultdict(dict)

        skipped_missing_id = 0
        skipped_missing_title = 0

        try:

            cursor = conn.execute(
                f"""
                SELECT {self.SELECT_FIELDS}
                FROM anime_master
                """
            )

            for raw_row in cursor:

                row = dict(raw_row)

                anime_id = row.get("mal_id")

                title = (
                    row.get("master_title")
                    or row.get("title")
                )

                if anime_id is None:
                    skipped_missing_id += 1
                    continue

                if not isinstance(title, str) or not title.strip():
                    skipped_missing_title += 1
                    continue

                anime = {
                    "anime_id": anime_id,
                    "title": title.strip(),

                    "synopsis": (
                        row.get("synopsis_raw")
                        or row.get("synopsis")
                        or ""
                    ),

                    "score": row.get("score"),
                    "popularity": row.get("popularity"),

                    "year": (
                        row.get("release_year")
                        or row.get("year")
                    ),

                    "image_url": row.get("image_url"),
                    "mal_url": row.get("mal_url"),
                }

                anime_index = len(catalogue)

                catalogue.append(anime)

                best_evidence = {}

                for field, field_weight in self.FIELD_WEIGHTS.items():

                    tags = self._parse_values(row.get(field))

                    for tag in tags:

                        previous = best_evidence.get(tag)

                        if (
                            previous is None
                            or field_weight > previous["weight"]
                        ):

                            best_evidence[tag] = {
                                "field": field,
                                "weight": field_weight,
                            }

                for tag, evidence in best_evidence.items():

                    postings[tag][anime_index] = evidence

            total_anime = len(catalogue)

            if total_anime == 0:
                raise ValueError(
                    "No valid titled anime records found."
                )

            tag_idf = {}

            for tag, anime_matches in postings.items():

                document_frequency = len(anime_matches)

                tag_idf[tag] = (
                    1.0
                    + math.log(
                        (total_anime + 1)
                        / (document_frequency + 1)
                    )
                )

            self._catalogue = catalogue
            self._postings = dict(postings)
            self._tag_idf = tag_idf

            self.index_size = total_anime
            self.unique_tag_count = len(postings)

            self.skipped_missing_id = skipped_missing_id
            self.skipped_missing_title = skipped_missing_title

        finally:
            conn.close()

        self.index_build_seconds = round(
            time.time() - start_time,
            3
        )

    # --------------------------------------------------
    # 4. DISCOVERY QUERY PREPARATION
    # --------------------------------------------------

    def _prepare_query(self, mapped):

        if not isinstance(mapped, dict):
            raise TypeError(
                "Expected DiscoveryTagMapper output as a dictionary."
            )

        canonical_tags = mapped.get("canonical_tags")

        if not isinstance(canonical_tags, list):
            raise ValueError(
                "Mapper output does not contain canonical_tags."
            )

        query_tags = []
        seen_tags = set()

        for item in canonical_tags:

            if not isinstance(item, dict):
                continue

            role = item.get("role")

            if role not in self.ROLE_WEIGHTS:
                continue

            tag = self._canonicalize(
                item.get("canonical_tag")
            )

            if not tag or tag in seen_tags:
                continue

            try:
                score = float(item.get("score", 0.0))
            except (TypeError, ValueError):
                continue

            if not math.isfinite(score):
                continue

            seen_tags.add(tag)

            query_tags.append({
                "tag": tag,
                "role": role,
                "model_score": score,
                "role_weight": self.ROLE_WEIGHTS[role],

                "has_content_advisory": bool(
                    item.get("has_content_advisory", False)
                ),

                "has_content_warning": bool(
                    item.get("has_content_warning", False)
                ),
            })

        if not query_tags:
            return []

        max_score = max(
            item["model_score"]
            for item in query_tags
        )

        for item in query_tags:

            difference = item["model_score"] - max_score

            item["confidence_weight"] = math.exp(
                max(-8.0, difference)
            )

        return query_tags

    # --------------------------------------------------
    # 5. QUERY WEIGHTS
    # --------------------------------------------------

    def _calculate_query_weights(self, query_tags):

        if not self._tag_idf:
            return 0.0

        # Missing catalogue tags remain unmatched evidence.
        # Cap their IDF rather than assigning an artificial
        # maximum based on the entire catalogue size.
        unknown_tag_idf = max(self._tag_idf.values())

        for item in query_tags:

            tag = item["tag"]

            is_indexed = tag in self._tag_idf

            idf = self._tag_idf.get(
                tag,
                unknown_tag_idf
            )

            item["idf"] = idf
            item["is_indexed"] = is_indexed

            item["query_weight"] = (
                item["role_weight"]
                * item["confidence_weight"]
                * idf
            )

        return sum(
            item["query_weight"]
            for item in query_tags
        )

    # --------------------------------------------------
    # 6. CANDIDATE RETRIEVAL
    # --------------------------------------------------

    def _retrieve_candidates(self, query_tags):

        candidate_evidence = defaultdict(dict)

        for query in query_tags:

            tag = query["tag"]

            for anime_index, evidence in self._postings.get(
                tag, {}
            ).items():

                candidate_evidence[anime_index][tag] = evidence

        return candidate_evidence

    # --------------------------------------------------
    # 7. RECOMMENDATION SCORING
    # --------------------------------------------------

    def _score_candidate(
        self,
        anime_index,
        evidence,
        query_tags,
        total_query_weight
    ):

        anime = self._catalogue[anime_index]

        raw_score = 0.0
        matched_query_weight = 0.0

        matched_tags = []
        field_matches = defaultdict(list)
        tag_contributions = []

        for query in query_tags:

            tag = query["tag"]

            matched_evidence = evidence.get(tag)

            if matched_evidence is None:
                continue

            field_weight = matched_evidence["weight"]
            query_weight = query["query_weight"]

            contribution = query_weight * field_weight

            raw_score += contribution
            matched_query_weight += query_weight

            matched_tags.append(tag)

            field_matches[
                matched_evidence["field"]
            ].append(tag)

            tag_contributions.append({
                "tag": tag,
                "role": query["role"],
                "model_score": round(
                    query["model_score"], 4
                ),
                "idf": round(query["idf"], 4),
                "field": matched_evidence["field"],
                "field_weight": field_weight,
                "contribution": round(contribution, 6),
            })

        if total_query_weight <= 0:
            return None

        coverage = (
            matched_query_weight / total_query_weight
        )

        relevance = raw_score / total_query_weight

        return {
            **anime,

            "match_score": round(
                relevance * 100.0, 4
            ),

            "tag_coverage": round(
                coverage * 100.0, 2
            ),

            "matched_tags": matched_tags,

            "matched_tag_count": len(matched_tags),

            "field_matches": dict(field_matches),

            "tag_contributions": tag_contributions,

            "matched_evidence_score": round(
                raw_score, 6
            ),
        }

    # --------------------------------------------------
    # 8. PUBLIC MATCHING METHOD
    # --------------------------------------------------

    def match(
        self,
        mapped,
        limit=20,
        exclude_anime_id=None
    ):

        if not isinstance(limit, int) or limit < 1:
            raise ValueError(
                "limit must be a positive integer."
            )

        self._load_catalogue()

        query_tags = self._prepare_query(mapped)

        if not query_tags:
            return []

        total_query_weight = (
            self._calculate_query_weights(query_tags)
        )

        if total_query_weight <= 0:
            return []

        candidates = self._retrieve_candidates(query_tags)

        if not candidates:
            return []

        results = []

        for anime_index, evidence in candidates.items():

            anime_id = self._catalogue[anime_index]["anime_id"]

            if (
                exclude_anime_id is not None
                and str(anime_id) == str(exclude_anime_id)
            ):
                continue

            result = self._score_candidate(
                anime_index,
                evidence,
                query_tags,
                total_query_weight
            )

            if result is not None:
                results.append(result)

        results.sort(
            key=lambda item: (
                item["match_score"],
                item["matched_tag_count"],
                item["tag_coverage"],
                item["score"] or 0
            ),
            reverse=True
        )

        return results[:limit]

    # --------------------------------------------------
    # 9. QUERY DIAGNOSTICS
    # --------------------------------------------------

    def get_query_diagnostics(self, mapped):

        self._load_catalogue()

        query_tags = self._prepare_query(mapped)

        total_weight = self._calculate_query_weights(
            query_tags
        )

        indexed_count = sum(
            item["is_indexed"]
            for item in query_tags
        )

        return {
            "predicted_query_tags": len(query_tags),
            "indexed_query_tags": indexed_count,
            "missing_query_tags": (
                len(query_tags) - indexed_count
            ),
            "catalogue_tag_coverage": round(
                indexed_count / len(query_tags) * 100, 2
            ) if query_tags else 0.0,
            "total_query_weight": round(total_weight, 4),
            "tags": query_tags,
        }

    # --------------------------------------------------
    # 10. INDEX INFORMATION
    # --------------------------------------------------

    def get_index_stats(self):

        if self._catalogue is None:
            return {
                "loaded": False,
                "database": str(self.db_path),
            }

        return {
            "loaded": True,
            "database": str(self.db_path),
            "anime_count": self.index_size,
            "unique_tag_count": self.unique_tag_count,
            "index_build_seconds": self.index_build_seconds,
            "skipped_missing_id": self.skipped_missing_id,
            "skipped_missing_title": self.skipped_missing_title,
        }

    # --------------------------------------------------
    # 11. CLEANUP
    # --------------------------------------------------

    def close(self):

        self._catalogue = None
        self._postings = None
        self._tag_idf = None

        self.index_build_seconds = None
        self.index_size = 0
        self.unique_tag_count = 0
