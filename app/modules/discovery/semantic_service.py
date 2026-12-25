import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd


class SemanticDiscoveryService:
    """
    Semantic anime retrieval with narrative-aware reranking.

    The existing synopsis classifier and tag matcher remain independent.
    """

    MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

    EMBEDDING_PATH = (
        "models/semantic_embeddings_v1/"
        "recovery_missing_batches_v1/"
        "unique_synopsis_embeddings_v1_recovered.npy"
    )

    MAPPING_PATH = (
        "savepoints/SP_20261122_045139_UTC_recovery_system_verified/"
        "project_snapshot/models/semantic_embeddings_v1/"
        "metadata/catalogue_embedding_map_v1.parquet"
    )

    DATABASE_PATH = "database/anime_discovery.db"

    AUDIENCE_PATH = (
        "checkpoints/audience_features_v1/"
        "audience_feature_table_v1.parquet"
    )

    SELECT_SQL = """
        SELECT
            mal_id, master_title, offline_title,
            english_title, japanese_title,
            master_alternate_titles, primary_title,
            synopsis, rating, master_type, offline_type,
            images,
            synopsis_quality_status_v1_3,
            quality_primary_eligible, quality_reduced_confidence,
            master_genres_normalized, master_themes_normalized,
            narrative_themes, narrative_structure,
            tone_emotional, setting_worldbuilding,
            narrative_tropes
        FROM anime_master
    """

    # Direct vocabulary matches plus common natural-language variants.
    THEME_ALIASES = {
        "betrayal": ["betrayed", "betrayal", "backstabbed", "backstabbing"],
        "revenge": ["revenge", "revenge story", "vengeance", "revenge plot"],
        "conspiracy": ["conspiracy", "conspiracies", "cover up", "cover-up"],
        "cultivation": ["cultivation", "cultivator", "cultivators", "xianxia"],
        "reincarnation": ["reincarnation", "reincarnated", "reborn", "reincarnates"],
        "survival": ["survival", "survive", "surviving"],
        "survival game": ["survival game", "death game", "battle royale"],
        "bullying": ["bullying", "bullied", "bully"],
        "corruption": ["corruption", "corrupt system"],
        "orphan": ["orphan", "orphaned"],
        "human experimentation": [
            "human experimentation", "experiments on humans",
            "human experiments"
        ],
        "war": ["war", "warfare"],
        "politics": ["politics", "political", "political intrigue"],
        "rivalry": ["rivalry", "rivals", "rival"],
        "found family": ["found family"],
        "coming of age": ["coming of age", "growing up"],
        "identity search": ["identity crisis", "search for identity"],
        "secret identity": ["secret identity", "hidden identity"],
        "death": ["death", "murder", "murdered"],
        "friendship": ["friendship", "friends"],
        "competition": ["competition", "competitive"],
        "family feud": ["family feud", "feuding families"],
        "survival game": ["survival game", "death game"],
    }

    # Terms that are not meaningful enough to reward on their own.
    IGNORED_LABELS = {
        "family",
        "family life",
        "philosophy",
        "daily life",
        "ganbatte",
    }

    def __init__(self, project_root="."):
        self.project_root = Path(project_root).resolve()

        self.embeddings = None
        self.mapping = None
        self.metadata = {}
        self.audience = {}

        self.model = None
        self.loaded = False

        self.valid_embedding_rows = 0
        self.skipped_sentinel_rows = 0
        self.skipped_quality_rows = 0
        self.skipped_hentai_rows = 0

    def _path(self, relative_path):
        return self.project_root / relative_path

    @staticmethod
    def _parse_json(value):
        if not value:
            return []

        if isinstance(value, list):
            return value

        try:
            result = json.loads(value)
            return result if isinstance(result, list) else []
        except (ValueError, TypeError):
            return []

    @staticmethod
    def _normalize(value):
        return " ".join(
            str(value).lower().replace("_", " ").replace("-", " ").split()
        )

    def load(self):
        if self.loaded:
            return self

        embedding_path = self._path(self.EMBEDDING_PATH)
        mapping_path = self._path(self.MAPPING_PATH)
        database_path = self._path(self.DATABASE_PATH)
        audience_path = self._path(self.AUDIENCE_PATH)

        for path in (
            embedding_path, mapping_path,
            database_path, audience_path
        ):
            if not path.exists():
                raise FileNotFoundError(path)

        self.embeddings = np.load(
            embedding_path,
            mmap_mode="r"
        )

        if (
            self.embeddings.ndim != 2
            or self.embeddings.shape[1] != 384
        ):
            raise ValueError(
                f"Unexpected embedding shape: {self.embeddings.shape}"
            )

        self.mapping = pd.read_parquet(mapping_path)

        required = {"mal_id", "synopsis_id"}
        if not required.issubset(self.mapping.columns):
            raise ValueError("Embedding mapping is missing required columns.")

        conn = sqlite3.connect(
            f"file:{database_path}?mode=ro",
            uri=True
        )

        try:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(self.SELECT_SQL).fetchall()
        finally:
            conn.close()

        self.metadata = {
            str(row["mal_id"]): dict(row)
            for row in rows
            if row["mal_id"] is not None
        }

        audience_df = pd.read_parquet(audience_path)

        audience_columns = [
            "mal_id",
            "audience_quality_signal",
            "audience_engagement_signal",
            "bayesian_score_percentile",
        ]

        audience_df = audience_df[
            [column for column in audience_columns
             if column in audience_df.columns]
        ].copy()

        audience_df["mal_id"] = (
            pd.to_numeric(audience_df["mal_id"], errors="coerce")
        )
        audience_df = audience_df.dropna(subset=["mal_id"])
        audience_df["mal_id"] = audience_df["mal_id"].astype("int64")

        self.audience = (
            audience_df.set_index("mal_id").to_dict(orient="index")
        )

        self.loaded = True
        return self

    def _load_model(self):
        if self.model is None:
            from sentence_transformers import SentenceTransformer

            self.model = SentenceTransformer(
                self.MODEL_NAME,
                device="cpu"
            )

        return self.model

    def _extract_query_themes(self, query):
        normalized_query = self._normalize(query)
        padded_query = f" {normalized_query} "
        matched = set()

        # Recognize aliases for common natural-language themes.
        for theme, aliases in self.THEME_ALIASES.items():
            for alias in aliases:
                normalized_alias = self._normalize(alias)
                if normalized_alias and f" {normalized_alias} " in padded_query:
                    matched.add(theme)
                    break

        # Recognize exact labels from structured catalogue themes
        # and narrative themes.
        for theme in self._all_catalogue_themes:
            normalized_theme = self._normalize(theme)
            if (
                normalized_theme
                and f" {normalized_theme} " in padded_query
                and normalized_theme not in self.IGNORED_LABELS
            ):
                matched.add(normalized_theme)

        return sorted(matched)

    def _extract_query_concepts(self, query):
        """
        Extract independently searchable concepts from natural-language queries.
        These concepts supplement, never replace, whole-query semantic retrieval.
        """
        text = self._normalize(query)
        padded = f" {text} "

        concept_groups = {
            "betrayal": {
                "triggers": [
                    "betrayed", "betrayal", "backstabbed",
                    "backstabbing", "abandoned", "framed",
                    "deceived", "double crossed", "double-crossed",
                ],
                "prompt": (
                    "An anime story in which the protagonist is betrayed "
                    "by people they trusted, such as friends, allies, family, "
                    "or an organization. The protagonist is abandoned, "
                    "framed, deceived, falsely accused, or seriously wronged, "
                    "and must deal with the consequences of that betrayal."
                ),
            },
            "power_progression": {
                "triggers": [
                    "becomes powerful", "become powerful",
                    "gets stronger", "becomes stronger",
                    "grows stronger", "gains power",
                    "gain power", "powerful protagonist",
                    "overpowered protagonist", "levels up",
                    "leveling up", "awakens power",
                    "awakens powers", "power progression",
                ],
                "prompt": (
                    "An anime story about a protagonist who begins weak, "
                    "powerless, or at a disadvantage and gradually becomes "
                    "stronger through training, combat experience, perseverance, "
                    "or overcoming difficult challenges. The story emphasizes "
                    "a sustained progression in the protagonist's strength, "
                    "skills, abilities, or power level over time."
                ),
            },
            "revenge": {
                "triggers": [
                    "revenge", "vengeance", "retaliation",
                    "seeks revenge", "seeking revenge",
                ],
                "prompt": (
                    "An anime story focused on revenge, vengeance, "
                    "retaliation, or settling a personal score."
                ),
            },
            "isekai": {
                "triggers": [
                    "isekai", "another world", "different world",
                    "transported to another world",
                    "reincarnated in another world",
                ],
                "prompt": (
                    "An isekai anime about a character transported, "
                    "summoned, or reincarnated into another world."
                ),
            },
        }

        concepts = {}

        for name, config in concept_groups.items():
            if any(
                f" {self._normalize(trigger)} " in padded
                for trigger in config["triggers"]
            ):
                concepts[name] = config["prompt"]

        return concepts

    @property
    def _all_catalogue_themes(self):
        themes = set()

        for record in self.metadata.values():
            for field in (
                "master_themes_normalized",
                "narrative_themes",
            ):
                for theme in self._parse_json(record.get(field)):
                    if isinstance(theme, str):
                        normalized = self._normalize(theme)
                        if normalized and normalized not in self.IGNORED_LABELS:
                            themes.add(normalized)

        return themes

    def _theme_evidence(self, record, query_themes):
        evidence = {
            "master_themes": [],
            "narrative_themes": [],
            "narrative_tropes": [],
        }

        if not query_themes:
            return evidence

        fields = {
            "master_themes": "master_themes_normalized",
            "narrative_themes": "narrative_themes",
            "narrative_tropes": "narrative_tropes",
        }

        available = {}

        for evidence_type, field in fields.items():
            available[evidence_type] = {
                self._normalize(value)
                for value in self._parse_json(record.get(field))
                if isinstance(value, str)
            }

        for theme in query_themes:
            normalized_theme = self._normalize(theme)

            if normalized_theme in available["master_themes"]:
                evidence["master_themes"].append(theme)

            if normalized_theme in available["narrative_themes"]:
                evidence["narrative_themes"].append(theme)

            # Trope labels are noisy. Do not use them as independent
            # evidence for isekai; structured catalogue themes are stronger.
            if (
                normalized_theme != "isekai"
                and normalized_theme in available["narrative_tropes"]
            ):
                evidence["narrative_tropes"].append(theme)

        return evidence

    def _synopsis_concept_evidence(self, record, query_concepts):
        """
        Find direct textual evidence for detected query concepts.
        This is supporting evidence, not a complete NLP fact extractor.
        """
        synopsis = self._normalize(record.get("synopsis") or "")
        padded = f" {synopsis} "

        evidence_terms = {
            "betrayal": [
                "betrayed", "betrayal", "backstabbed", "backstabbing",
                "abandoned by", "was abandoned", "framed for",
                "deceived by", "double crossed", "wronged by",
                "wronged him", "wronged her", "wronged them",
                "those who wronged", "tricked into",
                "tricked by", "betrayal at the hands",
                "betrayal by", "turned against",
                "turns against him", "turns against her",
                "everyone turns against", "lost trust in",
            ],
            "power_progression": [
                "becomes stronger", "become stronger",
                "grows stronger", "grow stronger",
                "gets stronger", "gains power", "gain power",
                "gained power", "gaining power",
                "awakens his power", "awakens her power",
                "awakens their power", "awakens his abilities",
                "awakens her abilities", "awakens their abilities",
                "fully awaken", "unlocks his power",
                "unlocks her power", "unlocks their power",
                "unlocks new abilities", "levels up", "leveling up",
                "trains to become stronger", "trains to grow stronger",
                "develops his abilities", "develops her abilities",
                "develops their abilities", "develops his powers",
                "develops her powers", "develops their powers",
                "increases his strength", "increases her strength",
                "increases their strength", "grows in strength",
                "grows in power", "growing in power",
                "gaining new abilities", "gains new abilities",
                "acquires new abilities", "improves his skills",
                "improves her skills", "master his powers",
                "master her powers",
            ],
            "revenge": [
                "revenge", "vengeance", "retaliation",
                "seeks revenge", "seeking revenge",
                "swears revenge", "takes revenge",
            ],
            "isekai": [
                "another world", "different world",
                "transported to another world",
                "reincarnated in another world",
                "summoned to another world",
            ],
        }

        evidence = {}

        for concept in query_concepts:
            matches = [
                term for term in evidence_terms.get(concept, [])
                if f" {self._normalize(term)} " in padded
            ]

            # Structured catalogue evidence is particularly useful for isekai.
            if concept == "isekai":
                master_themes = {
                    self._normalize(value)
                    for value in self._parse_json(
                        record.get("master_themes_normalized")
                    )
                    if isinstance(value, str)
                }
                if "isekai" in master_themes:
                    matches.append("catalogue theme: isekai")

            evidence[concept] = {
                "supported": bool(matches),
                "matches": sorted(set(matches)),
            }

        return evidence

    @staticmethod
    def _safe_signal(value):
        try:
            value = float(value)
            if np.isfinite(value):
                return float(np.clip(value, 0.0, 1.0))
        except (TypeError, ValueError):
            pass
        return None

    def search(
        self,
        query,
        limit=20,
        include_reduced_confidence=True,
        include_hentai=False,
        candidate_limit=300,
    ):
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")

        if not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer.")

        if not isinstance(candidate_limit, int) or candidate_limit < limit:
            raise ValueError("candidate_limit must be an integer >= limit.")

        self.load()

        self.skipped_sentinel_rows = 0
        self.skipped_quality_rows = 0
        self.skipped_hentai_rows = 0
        self.valid_embedding_rows = 0

        query_themes = self._extract_query_themes(query)
        query_concepts = self._extract_query_concepts(query)

        model = self._load_model()

        query_texts = [query.strip()] + list(query_concepts.values())

        query_vectors = model.encode(
            query_texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        ).astype(np.float32)

        if query_vectors.shape != (len(query_texts), 384):
            raise ValueError(
                f"Unexpected query embedding shape: {query_vectors.shape}"
            )

        query_vector = query_vectors[0]
        concept_vectors = query_vectors[1:]

        mapping_ids = pd.to_numeric(
            self.mapping["synopsis_id"],
            errors="coerce"
        ).fillna(-1).astype(np.int64).to_numpy()

        mal_ids = self.mapping["mal_id"].to_numpy()

        valid_mask = (
            (mapping_ids >= 0)
            & (mapping_ids < self.embeddings.shape[0])
        )

        self.skipped_sentinel_rows = int((~valid_mask).sum())

        candidate_rows = []

        for position in np.flatnonzero(valid_mask):
            if pd.isna(mal_ids[position]):
                continue

            mal_id = int(mal_ids[position])
            record = self.metadata.get(str(mal_id))

            if record is None:
                continue

            rating = self._normalize(record.get("rating") or "")
            if not include_hentai and "hentai" in rating:
                self.skipped_hentai_rows += 1
                continue

            quality_status = (
                record.get("synopsis_quality_status_v1_3")
                or "unavailable"
            )

            primary = bool(record.get("quality_primary_eligible"))
            reduced = bool(record.get("quality_reduced_confidence"))

            if not primary and not (
                include_reduced_confidence and reduced
            ):
                self.skipped_quality_rows += 1
                continue

            candidate_rows.append((
                int(mapping_ids[position]),
                mal_id,
                record,
                quality_status,
                primary
            ))

        if not candidate_rows:
            return []

        embedding_ids = np.fromiter(
            (item[0] for item in candidate_rows),
            dtype=np.int64
        )

        candidate_vectors = self.embeddings[embedding_ids]

        similarities = np.asarray(
            candidate_vectors @ query_vector,
            dtype=np.float32
        )

        if len(concept_vectors):
            concept_similarities = np.asarray(
                candidate_vectors @ concept_vectors.T,
                dtype=np.float32
            )
        else:
            concept_similarities = np.empty(
                (len(candidate_rows), 0),
                dtype=np.float32
            )

        self.valid_embedding_rows = len(candidate_rows)

        # Retrieve candidates using the full query AND each detected concept.
        # This prevents a strong match to only one part of a query from
        # excluding candidates that better match its other concepts.
        pool_size = min(candidate_limit, len(candidate_rows))

        retrieval_positions = set(
            np.argsort(similarities)[::-1][:pool_size].tolist()
        )

        for concept_index in range(concept_similarities.shape[1]):
            concept_order = np.argsort(
                concept_similarities[:, concept_index]
            )[::-1][:pool_size]

            retrieval_positions.update(concept_order.tolist())

        # Preserve full-query similarity as the initial ordering.
        order = np.array(
            sorted(
                retrieval_positions,
                key=lambda index: similarities[index],
                reverse=True
            ),
            dtype=np.int64
        )

        results = []

        for index in order:
            _, mal_id, record, quality_status, primary = (
                candidate_rows[index]
            )

            semantic_score = float(similarities[index])

            concept_scores = {
                name: float(concept_similarities[index, position])
                for position, name in enumerate(query_concepts)
            }

            # Reward concept matches only above a conservative similarity
            # floor. Each concept contributes independently, with a cap.
            concept_boost = sum(
                min(0.025, max(0.0, score - 0.30) * 0.075)
                for score in concept_scores.values()
            )

            theme_evidence = self._theme_evidence(
                record, query_themes
            )

            concept_evidence = self._synopsis_concept_evidence(
                record, query_concepts
            )

            concept_coverage = (
                sum(
                    item["supported"]
                    for item in concept_evidence.values()
                ) / len(concept_evidence)
                if concept_evidence else 1.0
            )

            # Penalize unsupported parts of multi-concept queries gently.
            # Semantic similarity remains the primary ranking signal.
            concept_evidence_penalty = (
                0.025 * (1.0 - concept_coverage)
                if len(query_concepts) > 1 else 0.0
            )

            matched_themes = sorted({
                theme
                for themes in theme_evidence.values()
                for theme in themes
            })

            audience = self.audience.get(mal_id, {})

            quality_signal = self._safe_signal(
                audience.get("audience_quality_signal")
            )
            engagement_signal = self._safe_signal(
                audience.get("audience_engagement_signal")
            )

            # Structured catalogue themes are strongest evidence.
            # Narrative themes are secondary; trope labels are weak support.
            narrative_boost = min(
                0.06,
                0.035 * len(theme_evidence["master_themes"])
                + 0.02 * len(theme_evidence["narrative_themes"])
                + 0.0075 * len(theme_evidence["narrative_tropes"])
            )

            quality_penalty = 0.0 if primary else 0.025

            audience_quality_boost = (
                0.015 * quality_signal
                if quality_signal is not None else 0.0
            )

            engagement_boost = (
                0.005 * engagement_signal
                if engagement_signal is not None else 0.0
            )

            final_score = (
                semantic_score
                + concept_boost
                + narrative_boost
                - concept_evidence_penalty
                - quality_penalty
                + audience_quality_boost
                + engagement_boost
            )

            results.append({
                "mal_id": mal_id,
                "title": record.get("master_title"),
                "master_title": record.get("master_title"),
                "primary_title": record.get("primary_title"),
                "offline_title": record.get("offline_title"),
                "english_title": record.get("english_title"),
                "japanese_title": record.get("japanese_title"),
                "master_alternate_titles": record.get("master_alternate_titles"),
                "master_type": record.get("master_type"),
                "offline_type": record.get("offline_type"),
                "images": record.get("images"),
                "synopsis": record.get("synopsis"),
                "semantic_score": round(semantic_score, 6),
                "concept_scores": {
                    name: round(score, 6)
                    for name, score in concept_scores.items()
                },
                "concept_boost": round(concept_boost, 6),
                "concept_evidence": concept_evidence,
                "concept_coverage": round(concept_coverage, 4),
                "concept_evidence_penalty": round(
                    concept_evidence_penalty, 6
                ),
                "narrative_boost": round(narrative_boost, 6),
                "quality_penalty": round(quality_penalty, 6),
                "audience_quality_boost": round(
                    audience_quality_boost, 6
                ),
                "engagement_boost": round(engagement_boost, 6),
                "final_score": round(final_score, 6),
                "matched_query_themes": matched_themes,
                "matched_theme_evidence": theme_evidence,
                "query_themes": query_themes,
                "synopsis_quality": quality_status,
                "primary_eligible": primary,
                "rating": record.get("rating"),
                "audience_quality_signal": quality_signal,
                "audience_engagement_signal": engagement_signal,
                "genres": self._parse_json(
                    record.get("master_genres_normalized")
                ),
                "themes": self._parse_json(
                    record.get("master_themes_normalized")
                ),
                "narrative_themes": self._parse_json(
                    record.get("narrative_themes")
                ),
                "narrative_tropes": self._parse_json(
                    record.get("narrative_tropes")
                ),
            })

        results.sort(
            key=lambda item: (
                item["final_score"],
                item["semantic_score"]
            ),
            reverse=True
        )

        return results[:limit]

    def get_stats(self):
        return {
            "loaded": self.loaded,
            "embedding_shape": (
                tuple(self.embeddings.shape)
                if self.embeddings is not None else None
            ),
            "mapping_rows": (
                len(self.mapping)
                if self.mapping is not None else 0
            ),
            "metadata_rows": len(self.metadata),
            "audience_rows": len(self.audience),
            "valid_candidate_rows": self.valid_embedding_rows,
            "skipped_sentinel_rows": self.skipped_sentinel_rows,
            "skipped_quality_rows": self.skipped_quality_rows,
            "skipped_hentai_rows": self.skipped_hentai_rows,
            "model_loaded": self.model is not None,
        }

    def close(self):
        self.model = None
        self.embeddings = None
        self.mapping = None
        self.metadata = {}
        self.audience = {}
        self.loaded = False
