import pandas as pd
from fastapi import HTTPException

from app.schemas.request import CatFeatures
from app.schemas.response import RankResponse, RankedBreed
from app.services.model_loader import load_model_bundle


class CatRanker:
    def __init__(self) -> None:
        bundle = load_model_bundle()
        self.model = bundle.model
        self.class_names = bundle.class_names

    def rank(self, features: CatFeatures, candidate_breeds: list[str]) -> RankResponse:
        known_candidates = [breed for breed in candidate_breeds if breed in self.class_names]
        if not known_candidates:
            raise HTTPException(
                status_code=400,
                detail="None of candidateBreeds are known by the ranking model",
            )

        input_df = pd.DataFrame([{
            "woolLength": features.woolLength,
            "woolColor": features.woolColor,
            "woolType": features.woolType,
            "earType": features.earType,
            "eyeColor": features.eyeColor,
            "eyeShape": features.eyeShape,
            "physique": features.physique,
            "tail": features.tail,
            "paws": features.paws,
        }])

        probabilities = self.model.predict_proba(input_df)[0]
        all_scores = dict(zip(self.class_names, probabilities))

        filtered_scores = [
            RankedBreed(breed=breed, score=float(all_scores[breed]))
            for breed in known_candidates
        ]
        filtered_scores.sort(key=lambda x: x.score, reverse=True)

        selected = filtered_scores[0]

        return RankResponse(
            selectedBreed=selected.breed,
            confidence=selected.score,
            ranking=filtered_scores,
        )
