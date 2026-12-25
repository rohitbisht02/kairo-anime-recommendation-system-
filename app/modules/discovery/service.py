import os
import json
import joblib
import numpy as np

class DiscoveryService:

    THRESHOLD = -0.75

    def __init__(self, project_root):
        self.project_root = project_root
        models_dir = os.path.join(project_root, "models")

        self.model_path = os.path.join(
            project_root, "project_analysis",
            "hinge_recovery_v1", "sgd_hinge_recovered_v1.joblib"
        )
        self.vectorizer_path = os.path.join(
            models_dir, "baseline_v1",
            "tfidf_vectorizer_v1.joblib"
        )
        self.vocabulary_path = os.path.join(
            project_root, "project_analysis",
            "hinge_recovery_v1", "tag_vocabulary_v1.json"
        )

        self.model = None
        self.vectorizer = None
        self.tag_vocabulary = None

    def load(self):
        self.model = joblib.load(self.model_path)
        self.vectorizer = joblib.load(self.vectorizer_path)

        with open(self.vocabulary_path, "r", encoding="utf-8") as f:
            vocab = json.load(f)

        if isinstance(vocab, list):
            self.tag_vocabulary = vocab
        elif isinstance(vocab, dict):
            self.tag_vocabulary = vocab.get("tags", list(vocab.values()))
        else:
            raise ValueError("Unsupported vocabulary format")

        if len(self.tag_vocabulary) != 390:
            raise ValueError(f"Expected 365 tags, got {len(self.tag_vocabulary)}")

        return self

    def predict(self, synopsis, top_n=20):
        if self.model is None:
            raise RuntimeError("Call load() before predict().")

        if not synopsis or not synopsis.strip():
            return {"predicted_tags": [], "top_tags": [], "scores": {}}

        X = self.vectorizer.transform([synopsis])
        scores = np.asarray(self.model.decision_function(X)).reshape(-1)

        predicted_idx = np.where(scores > self.THRESHOLD)[0]
        predicted_tags = [self.tag_vocabulary[i] for i in predicted_idx]

        top_idx = np.argsort(scores)[::-1][:top_n]
        top_tags = [
            {"tag": self.tag_vocabulary[i], "score": float(scores[i])}
            for i in top_idx
        ]

        return {
            "predicted_tags": predicted_tags,
            "top_tags": top_tags,
            "scores": scores.tolist(),
            "threshold": self.THRESHOLD
        }
