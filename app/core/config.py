from pathlib import Path
import os

from pydantic import BaseModel


BASE_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseModel):
    app_name: str = os.getenv("CAT_MODEL_RANKING_APP_NAME", "Cat Breed Ranking Service")
    model_path: Path = Path(
        os.getenv(
            "CAT_MODEL_RANKING_MODEL_PATH",
            str(BASE_DIR / "app" / "models" / "cat_model.joblib"),
        )
    )
    cors_origins: list[str] = [
        origin.strip()
        for origin in os.getenv(
            "CAT_MODEL_RANKING_CORS_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173",
        ).split(",")
        if origin.strip()
    ]


settings = Settings()
