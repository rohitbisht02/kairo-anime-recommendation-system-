
import json
import re
import sqlite3
from pathlib import Path
from collections import defaultdict


class DiscoveryTagMapper:

    # ---------------------------------------------------------
    # 1. TAXONOMY CATEGORY DEFINITIONS
    # ---------------------------------------------------------

    PRIMARY_CATEGORIES = {
        "genre",
    }

    SUPPORTING_CATEGORIES = {
        "narrative_theme",
        "setting_worldbuilding",
        "species_entities",
        "activities_and_interests",
        "character_archetypes",
        "relationships_representation",
        "narrative_tropes",
        "tone_emotional",
        "powers_abilities",
        "conflict_and_combat",
        "crime_and_investigation",
        "visual_style",
        "artistic_style",
        "conflict_and_crisis",
        "transformation_tropes",
        "narrative_structure",
    }

    CONTEXTUAL_CATEGORIES = {
        "cast_composition",
        "geographic_context",
        "temporal_setting",
        "audience_demographics",
        "production_source",
        "format_technical",
        "franchise_relationship",
        "animation_technique",
        "cultural_context",
        "language_and_dialogue",
    }

    ADVISORY_CATEGORIES = {
        "content_advisory",
        "audience_suitability",
    }

    LOW_INFORMATION_TAGS = {
        "new",
        "present",
        "place",
        "time",
        "earth",
        "tropes",
        "work",
    }

    RELEVANCE_WEIGHTS = {
        "primary": 3.0,
        "supporting": 2.0,
        "contextual": 0.5,
        "advisory": 0.0,
        "excluded": 0.0,
        "review": 0.0,
    }

    # ---------------------------------------------------------
    # 2. VERIFIED CANONICAL ALIASES
    # ---------------------------------------------------------
    # Keys are alternate forms.
    # Values are canonical concepts.
    #
    # These aliases are used for deduplication.
    # Original model predictions are preserved.
    #
    # Do not add uncertain synonyms without checking meaning.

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

    # ---------------------------------------------------------
    # 3. INITIALIZATION
    # ---------------------------------------------------------

    def __init__(self, project_root):

        self.project_root = Path(project_root)

        self.vocabulary_path = (
            self.project_root
            / "project_analysis"
            / "hinge_recovery_v1"
            / "tag_vocabulary_v1.json"
        )

        self.database_path = (
            self.project_root
            / "database"
            / "anime_discovery.db"
        )

        self.vocabulary = []
        self.taxonomy = {}

    # ---------------------------------------------------------
    # 4. TEXT NORMALIZATION
    # ---------------------------------------------------------

    @staticmethod
    def normalize_text(value):

        value = str(value).lower().strip()

        value = value.replace("&", " and ")

        value = re.sub(
            r"[^a-z0-9]+",
            " ",
            value
        )

        value = re.sub(
            r"\s+",
            " ",
            value
        )

        return value.strip()

    def canonicalize(self, tag):

        normalized = self.normalize_text(tag)

        return self.APPROVED_ALIASES.get(
            normalized,
            normalized
        )

    # ---------------------------------------------------------
    # 5. LOAD VOCABULARY AND TAXONOMY
    # ---------------------------------------------------------

    def load(self):

        if not self.vocabulary_path.exists():
            raise FileNotFoundError(
                f"Vocabulary not found: {self.vocabulary_path}"
            )

        if not self.database_path.exists():
            raise FileNotFoundError(
                f"Database not found: {self.database_path}"
            )

        with open(
            self.vocabulary_path,
            "r",
            encoding="utf-8"
        ) as file:

            self.vocabulary = json.load(file)

        if not isinstance(self.vocabulary, list):
            raise ValueError(
                "Expected vocabulary to be a list."
            )

        if len(self.vocabulary) != 390:
            raise ValueError(
                f"Expected 390 tags, got {len(self.vocabulary)}"
            )

        uri = self.database_path.as_uri() + "?mode=ro"

        with sqlite3.connect(uri, uri=True) as conn:

            rows = conn.execute("""
                SELECT
                    tag,
                    frequency,
                    canonical_tag,
                    candidate_categories,
                    review_status
                FROM stg_tag_taxonomy
            """).fetchall()

        self.taxonomy = {}

        for (
            tag,
            frequency,
            canonical_tag,
            candidate_categories,
            review_status
        ) in rows:

            normalized_tag = self.normalize_text(tag)

            try:
                categories = json.loads(
                    candidate_categories or "[]"
                )
            except (ValueError, TypeError):
                categories = []

            record = self.taxonomy.setdefault(
                normalized_tag,
                {
                    "canonical_versions": set(),
                    "categories": set(),
                    "review_statuses": set(),
                    "frequency": 0,
                    "source_tags": set(),
                }
            )

            record["canonical_versions"].add(
                self.normalize_text(canonical_tag or tag)
            )

            record["categories"].update(categories)

            record["review_statuses"].add(
                review_status or "unknown"
            )

            record["frequency"] = max(
                record["frequency"],
                frequency or 0
            )

            record["source_tags"].add(tag)

        # Resolve duplicate taxonomy records.
        for record in self.taxonomy.values():

            record["canonical_versions"] = sorted(
                record["canonical_versions"]
            )

            record["categories"] = sorted(
                record["categories"]
            )

            record["review_statuses"] = sorted(
                record["review_statuses"]
            )

            record["source_tags"] = sorted(
                record["source_tags"]
            )

            record["canonical_tag"] = (
                record["canonical_versions"][0]
                if len(record["canonical_versions"]) == 1
                else None
            )

            record["review_status"] = (
                record["review_statuses"][0]
                if len(record["review_statuses"]) == 1
                else "conflict"
            )

        return self

    # ---------------------------------------------------------
    # 6. RECOMMENDATION ROLE CLASSIFICATION
    # ---------------------------------------------------------

    def _classify_role(
        self,
        normalized_tag,
        categories,
        taxonomy_status,
        canonical_conflict=False
    ):

        # Taxonomy conflicts must never become normal signals.
        if taxonomy_status == "conflict":

            return (
                "review",
                "conflicting_taxonomy_review_status"
            )

        if canonical_conflict:

            return (
                "review",
                "conflicting_canonical_mapping"
            )

        if normalized_tag in self.LOW_INFORMATION_TAGS:

            return (
                "excluded",
                "low_information"
            )

        # Genre is the strongest recommendation signal.
        if self.PRIMARY_CATEGORIES.intersection(categories):

            return (
                "primary",
                "primary_genre_signal"
            )

        # Narrative themes and descriptive concepts support
        # recommendation relevance.
        if self.SUPPORTING_CATEGORIES.intersection(categories):

            return (
                "supporting",
                "supporting_recommendation_signal"
            )

        if self.CONTEXTUAL_CATEGORIES.intersection(categories):

            return (
                "contextual",
                "contextual_metadata"
            )

        # Advisory-only tags do not influence similarity.
        if self.ADVISORY_CATEGORIES.intersection(categories):

            return (
                "advisory",
                "content_advisory_only"
            )

        return (
            "review",
            "unclassified_or_unreviewed"
        )

    # ---------------------------------------------------------
    # 7. MAP INDIVIDUAL MODEL PREDICTIONS
    # ---------------------------------------------------------

    def _get_tag_metadata(self, original_tag):

        normalized = self.normalize_text(original_tag)

        canonical = self.canonicalize(normalized)

        metadata = self.taxonomy.get(
            normalized,
            {}
        )

        categories = metadata.get(
            "categories",
            []
        )

        taxonomy_status = metadata.get(
            "review_status",
            "not_in_taxonomy"
        )

        canonical_conflict = (
            bool(metadata)
            and metadata.get("canonical_tag") is None
        )

        role, reason = self._classify_role(
            normalized,
            categories,
            taxonomy_status,
            canonical_conflict
        )

        has_content_advisory = bool(
            self.ADVISORY_CATEGORIES.intersection(categories)
        )

        has_audience_suitability = (
            "audience_suitability" in categories
        )

        has_content_warning = (
            "content_advisory" in categories
        )

        is_alias = (
            normalized in self.APPROVED_ALIASES
        )

        approved = (
            taxonomy_status == "approved"
        )

        return {
            "original_tag": original_tag,

            "normalized_tag": normalized,

            "canonical_tag": canonical,

            "is_alias": is_alias,

            "canonicalization_status": (
                "manually_verified_alias"
                if is_alias
                else "original_form"
            ),

            "categories": categories,

            "taxonomy_status": taxonomy_status,

            "mapping_status": (
                "approved"
                if approved
                else "needs_review"
            ),

            "role": role,

            "reason": reason,

            "relevance_weight": self.RELEVANCE_WEIGHTS[role],

            "has_content_advisory": has_content_advisory,

            "has_content_warning": has_content_warning,

            "has_audience_suitability": has_audience_suitability,

            "frequency": metadata.get("frequency"),
        }

    # ---------------------------------------------------------
    # 8. MERGE CANONICAL DUPLICATES
    # ---------------------------------------------------------

    def _merge_canonical_tags(self, raw_results):

        grouped = defaultdict(list)

        for item in raw_results:

            grouped[item["canonical_tag"]].append(item)

        canonical_results = []

        for canonical_tag, items in grouped.items():

            categories = sorted({
                category
                for item in items
                for category in item["categories"]
            })

            statuses = {
                item["taxonomy_status"]
                for item in items
            }

            taxonomy_status = (
                next(iter(statuses))
                if len(statuses) == 1
                else "conflict"
            )

            canonical_conflict = any(
                item["reason"] == "conflicting_canonical_mapping"
                for item in items
            )

            role, reason = self._classify_role(
                canonical_tag,
                categories,
                taxonomy_status,
                canonical_conflict
            )

            # Use the strongest individual score.
            # Never sum duplicate synonym scores.
            representative = max(
                items,
                key=lambda item: item["score"]
            )

            canonical_results.append({

                "canonical_tag": canonical_tag,

                "score": representative["score"],

                "role": role,

                "reason": reason,

                "relevance_weight": self.RELEVANCE_WEIGHTS[role],

                "categories": categories,

                "taxonomy_status": taxonomy_status,

                "mapping_status": (
                    "approved"
                    if taxonomy_status == "approved"
                    else "needs_review"
                ),

                "has_content_advisory": any(
                    item["has_content_advisory"]
                    for item in items
                ),

                "has_content_warning": any(
                    item["has_content_warning"]
                    for item in items
                ),

                "has_audience_suitability": any(
                    item["has_audience_suitability"]
                    for item in items
                ),

                "source_tags": [
                    item["original_tag"]
                    for item in items
                ],

                "source_scores": {
                    item["original_tag"]: item["score"]
                    for item in items
                },

                "duplicate_count": len(items),

                "frequency": max(
                    (
                        item["frequency"] or 0
                        for item in items
                    ),
                    default=0
                ),

            })

        canonical_results.sort(
            key=lambda item: item["score"],
            reverse=True
        )

        return canonical_results

    # ---------------------------------------------------------
    # 9. TRANSFORM MODEL PREDICTIONS
    # ---------------------------------------------------------

    def transform(self, prediction):

        if not self.vocabulary:
            raise RuntimeError(
                "Call load() before transform()."
            )

        scores = prediction.get(
            "scores",
            []
        )

        if len(scores) != len(self.vocabulary):
            raise ValueError(
                "Prediction score count does not match vocabulary size."
            )

        threshold = prediction.get(
            "threshold",
            -0.75
        )

        raw_results = []

        for index, score in enumerate(scores):

            score = float(score)

            if score <= threshold:
                continue

            tag = self.vocabulary[index]

            metadata = self._get_tag_metadata(tag)

            metadata["score"] = score

            raw_results.append(metadata)

        raw_results.sort(
            key=lambda item: item["score"],
            reverse=True
        )

        # Merge aliases and duplicate concepts.
        canonical_results = self._merge_canonical_tags(
            raw_results
        )

        # Recommendation-role groups use unique canonical concepts.
        role_groups = {

            "primary_tags": [
                item for item in canonical_results
                if item["role"] == "primary"
            ],

            "supporting_tags": [
                item for item in canonical_results
                if item["role"] == "supporting"
            ],

            "contextual_tags": [
                item for item in canonical_results
                if item["role"] == "contextual"
            ],

            "excluded_tags": [
                item for item in canonical_results
                if item["role"] == "excluded"
            ],

            "review_tags": [
                item for item in canonical_results
                if item["role"] == "review"
            ],

            "advisory_tags": [
                item for item in canonical_results
                if item["has_content_advisory"]
            ],

            "content_warning_tags": [
                item for item in canonical_results
                if item["has_content_warning"]
            ],

            "audience_suitability_tags": [
                item for item in canonical_results
                if item["has_audience_suitability"]
            ],
        }

        return {

            "threshold": threshold,

            # Original model predictions, including aliases.
            "total_predicted": len(raw_results),

            "raw_tags": raw_results,

            # Unique concepts after canonicalization.
            "total_canonical_tags": len(canonical_results),

            "canonical_tags": canonical_results,

            **role_groups,

        }
