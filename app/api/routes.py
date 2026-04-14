from functools import lru_cache

from fastapi import APIRouter, HTTPException
from app.schemas.request import RankRequest
from app.schemas.response import RankResponse
from app.schemas.ranker import CatRanker

router = APIRouter()


@lru_cache(maxsize=1)
def get_ranker() -> CatRanker:
    try:
        return CatRanker()
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/health")
def health() -> dict:
    return {"status": "ok"}


@router.post(
    "/rank",
    response_model=RankResponse,
    summary="Отобрать наиболее подходящую породу кошки",
    description=(
        "Принимает полный или частичный набор признаков кошки и ранжирует "
        "переданные candidateBreeds. Пропущенные признаки автоматически "
        "заполняются пайплайном модели."
    ),
)
def rank_cat_breed(request: RankRequest) -> RankResponse:
    ranker = get_ranker()
    return ranker.rank(
        features=request.features,
        candidate_breeds=request.candidateBreeds,
    )
