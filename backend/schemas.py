"""Request and response models for the FAQ API."""

from typing import Literal

from pydantic import BaseModel, field_validator

SearchDecision = Literal["answer", "choose", "clarify", "no_candidates"]


class SearchRequest(BaseModel):
    question: str

    @field_validator("question")
    @classmethod
    def require_question(cls, question: str) -> str:
        if not question.strip():
            raise ValueError("请输入问题。")
        return question


class FAQReference(BaseModel):
    faq_id: str
    standard_question: str


class FAQDetail(FAQReference):
    answer: str


class ModelMatch(FAQReference):
    score: float


class RankingPosition(BaseModel):
    rank: int
    score: float


class SourceRankings(BaseModel):
    tfidf: RankingPosition
    bilstm: RankingPosition
    bigru: RankingPosition


class FusedMatch(FAQReference):
    rrf_score: float
    source_rankings: SourceRankings


class Recommendation(FAQDetail):
    rrf_score: float


class IndependentRankings(BaseModel):
    tfidf: list[ModelMatch]
    bilstm: list[ModelMatch]
    bigru: list[ModelMatch]


class ChoicePreview(FAQReference):
    answer_preview: str


class Confidence(BaseModel):
    decision: SearchDecision
    needs_clarification: bool
    relative_margin: float | None
    selectable_faq_ids: list[str]
    choice_previews: list[ChoicePreview]


class SearchResponse(BaseModel):
    question: str
    recommendation: Recommendation | None
    best_match: FusedMatch | None
    rankings: IndependentRankings
    top5: list[FusedMatch]
    confidence: Confidence


class HealthResponse(BaseModel):
    status: Literal["ready", "unavailable"]
    faq_count: int
    models: list[str]
    device: Literal["cpu"] | None
    error_code: str | None = None
