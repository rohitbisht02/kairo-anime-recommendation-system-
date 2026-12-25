
import json
import sqlite3
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEEDBACK_DB = PROJECT_ROOT / "database" / "kairo_feedback.db"


# ============================================================
# FEEDBACK REASONS AND REWARDS
# ============================================================

POSITIVE_REASONS = {
    "similar_premise",
    "similar_themes",
    "similar_worldbuilding",
    "similar_characters",
    "similar_tone",
    "similar_action",
    "other",
}

NEGATIVE_REASONS = {
    "different_premise",
    "different_themes",
    "different_worldbuilding",
    "different_characters",
    "wrong_tone",
    "too_generic",
    "other",
}

FEEDBACK_REWARDS = {
    "positive": 3,
    "negative": -3,
    "already_watched": 0,
    "not_interested": -2,
}


# ============================================================
# REQUEST VALIDATION
# ============================================================

class FeedbackRequest(BaseModel):

    # Reject unexpected fields such as client-supplied reward.
    model_config = ConfigDict(extra="forbid")

    user_id: str | None = Field(default=None, max_length=128)
    session_id: str = Field(min_length=1, max_length=128)

    source_anime_id: int = Field(gt=0)
    recommended_anime_id: int = Field(gt=0)

    feedback_type: Literal[
        "positive",
        "negative",
        "already_watched",
        "not_interested",
    ]

    reason_codes: list[str] = Field(default_factory=list, max_length=7)
    explanation: str | None = Field(default=None, max_length=500)

    recommendation_rank: int | None = Field(default=None, ge=1)

    model_version: str = Field(
        default="similar_anime_v2",
        max_length=64,
    )

    @model_validator(mode="after")
    def validate_feedback(self):

        if self.source_anime_id == self.recommended_anime_id:
            raise ValueError(
                "Source anime and recommended anime cannot be identical."
            )

        if self.feedback_type == "positive":
            allowed_reasons = POSITIVE_REASONS

        elif self.feedback_type == "negative":
            allowed_reasons = NEGATIVE_REASONS

        else:
            allowed_reasons = set()

        invalid_reasons = set(self.reason_codes) - allowed_reasons

        if invalid_reasons:
            raise ValueError(
                f"Invalid reason codes for {self.feedback_type}: "
                f"{sorted(invalid_reasons)}"
            )

        if len(self.reason_codes) != len(set(self.reason_codes)):
            raise ValueError("Duplicate reason codes are not allowed.")

        if (
            self.feedback_type in {"already_watched", "not_interested"}
            and self.reason_codes
        ):
            raise ValueError(
                f"Reason codes are not supported for {self.feedback_type}."
            )

        if self.explanation is not None:
            self.explanation = self.explanation.strip() or None

        return self


# ============================================================
# DATABASE INITIALIZATION
# ============================================================

def initialize_feedback_database():

    FEEDBACK_DB.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(FEEDBACK_DB) as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS recommendation_feedback (

                feedback_id INTEGER PRIMARY KEY AUTOINCREMENT,

                user_id TEXT,
                session_id TEXT,

                source_anime_id INTEGER NOT NULL,
                recommended_anime_id INTEGER NOT NULL,

                feedback_type TEXT NOT NULL,
                reward INTEGER NOT NULL,

                reason TEXT,
                recommendation_rank INTEGER,

                model_version TEXT NOT NULL,

                created_at TEXT NOT NULL DEFAULT (
                    strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                )
            )
        """)

        columns = {
            row[1]
            for row in conn.execute(
                "PRAGMA table_info(recommendation_feedback)"
            ).fetchall()
        }

        if "reason_codes" not in columns:
            conn.execute("""
                ALTER TABLE recommendation_feedback
                ADD COLUMN reason_codes TEXT
            """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_feedback_user
            ON recommendation_feedback(user_id)
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_feedback_pair
            ON recommendation_feedback(
                source_anime_id,
                recommended_anime_id
            )
        """)

        conn.commit()


# ============================================================
# SAVE FEEDBACK
# ============================================================

def save_feedback(feedback: FeedbackRequest) -> int:

    # Reward is always assigned by the backend.
    reward = FEEDBACK_REWARDS[feedback.feedback_type]

    reason_codes_json = json.dumps(
        feedback.reason_codes,
        ensure_ascii=False,
    )

    with sqlite3.connect(FEEDBACK_DB) as conn:

        cursor = conn.execute(
            """
            INSERT INTO recommendation_feedback (

                user_id,
                session_id,

                source_anime_id,
                recommended_anime_id,

                feedback_type,
                reward,

                reason,
                recommendation_rank,

                model_version,
                reason_codes
            )

            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                feedback.user_id,
                feedback.session_id,

                feedback.source_anime_id,
                feedback.recommended_anime_id,

                feedback.feedback_type,
                reward,

                feedback.explanation,
                feedback.recommendation_rank,

                feedback.model_version,
                reason_codes_json,
            ),
        )

        conn.commit()

        return cursor.lastrowid
