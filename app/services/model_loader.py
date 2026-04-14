import joblib
from pathlib import Path
from typing import Optional

from app.core.config import settings


class ModelBundle:
    def __init__(self, model, class_names: list[str]):
        self.model = model
        self.class_names = class_names


_model_bundle: Optional[ModelBundle] = None


def load_model_bundle() -> ModelBundle:
    global _model_bundle

    if _model_bundle is not None:
        return _model_bundle

    model_path = Path(settings.model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    payload = joblib.load(model_path)

    if "model" not in payload or "class_names" not in payload:
        raise ValueError("Invalid model artifact format. Expected keys: model, class_names")

    _model_bundle = ModelBundle(
        model=payload["model"],
        class_names=payload["class_names"],
    )
    return _model_bundle
