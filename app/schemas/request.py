from typing import List, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


class CatFeatures(BaseModel):
    woolLength: Optional[str] = Field(
        None,
        description="Длина шерсти кошки. Поле необязательно.",
        example="короткошерстные",
    )
    woolColor: Optional[str] = Field(
        None,
        description="Окраска шерсти кошки. Поле необязательно.",
        example="однотонная",
    )
    woolType: Optional[str] = Field(
        None,
        description="Тип шерсти кошки. Поле необязательно.",
        example="гладкая",
    )
    earType: Optional[str] = Field(
        None,
        description="Форма ушей кошки. Поле необязательно.",
        example="острые",
    )
    eyeColor: Optional[str] = Field(
        None,
        description="Цвет глаз кошки. Поле необязательно.",
        example="зеленый",
    )
    eyeShape: Optional[str] = Field(
        None,
        description="Форма глаз кошки. Поле необязательно.",
        example="миндалевидные",
    )
    physique: Optional[str] = Field(
        None,
        description="Телосложение кошки. Поле необязательно.",
        example="иностранный",
    )
    tail: Optional[str] = Field(
        None,
        description="Хвост кошки. Поле необязательно.",
        example="длинный",
    )
    paws: Optional[str] = Field(
        None,
        description="Лапы кошки. Поле необязательно.",
        example="длинные",
    )

    @field_validator("woolLength", "woolColor", "woolType", "earType", "eyeColor", "eyeShape", "physique", "tail", "paws")
    @classmethod
    def normalize_str(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        normalized = value.strip().upper()
        return normalized or None

    @model_validator(mode="after")
    def validate_at_least_one_feature(self) -> "CatFeatures":
        if any(value is not None for value in self.model_dump().values()):
            return self
        raise ValueError("At least one feature must be provided")


class RankRequest(BaseModel):
    features: CatFeatures = Field(
        ...,
        description="Набор признаков кошки. Можно передавать только часть полей, но хотя бы одно поле должно быть заполнено.",
    )
    candidateBreeds: List[str] = Field(
        ...,
        min_length=1,
        description="Список пород для отбора. Используйте значения из обучающего датасета, например 'Абиссинская'.",
        example=["Абиссинская", "Бенгальская"],
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "features": {
                    "woolLength": "короткошерстные",
                    "woolColor": "тикированная",
                    "woolType": "гладкая",
                },
                "candidateBreeds": [
                    "Абиссинская",
                    "Бенгальская",
                ],
            }
        }
    }

    @field_validator("candidateBreeds")
    @classmethod
    def validate_candidates(cls, values: List[str]) -> List[str]:
        normalized = [v.strip().upper() for v in values if v and v.strip()]
        if not normalized:
            raise ValueError("candidateBreeds must not be empty")
        return normalized
