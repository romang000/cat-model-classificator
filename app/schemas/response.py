from pydantic import BaseModel
from typing import List


class RankedBreed(BaseModel):
    breed: str
    score: float


class RankResponse(BaseModel):
    selectedBreed: str
    confidence: float
    ranking: List[RankedBreed]
