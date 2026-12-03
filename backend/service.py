"""Adapt the shared FAQ inference pipeline to the API response contract."""

from collections.abc import Sequence
from pathlib import Path

from faq import FAQEntry, FAQMatch
from inference import PROJECT_DIR, FAQMatcher
from models import SiameseModel
from preprocessing import EncodingConfig
from retrieval import LexicalMatch

from .schemas import (
    ChoicePreview, Confidence, FAQDetail, FusedMatch, IndependentRankings,
    ModelMatch, RankingPosition, Recommendation, SearchResponse, SourceRankings,
)

TOP_K = 5
ANSWER_PREVIEW_LENGTH = 90


class FAQService:
    def __init__(self, matcher: FAQMatcher):
        self._matcher = matcher
        self._entries = {entry.faq_id: entry for entry in matcher.entries}

    @classmethod
    def load(cls, project_dir: Path = PROJECT_DIR) -> "FAQService":
        return cls(FAQMatcher.load(project_dir))

    @property
    def faq_count(self) -> int:
        return len(self._entries)

    @property
    def entries(self) -> tuple[FAQEntry, ...]:
        return self._matcher.entries

    @property
    def encoding_config(self) -> EncodingConfig:
        return self._matcher.encoding_config

    @property
    def loaded_models(self) -> tuple[tuple[str, SiameseModel], ...]:
        return self._matcher.loaded_models

    def with_models(self, models: dict[str, SiameseModel]) -> "FAQService":
        return FAQService(self._matcher.with_models(models))

    def get_faq(self, faq_id: str) -> FAQDetail | None:
        entry = self._entries.get(faq_id)
        if entry is None:
            return None
        return FAQDetail(faq_id=entry.faq_id, standard_question=entry.question, answer=entry.answer)

    def search(self, question: str) -> SearchResponse:
        results = self._matcher.search(question)
        rankings = {
            "tfidf": results.candidates,
            "bilstm": results.bilstm.matches,
            "bigru": results.bigru.matches,
        }
        positions = {
            source: {item.entry.faq_id: RankingPosition(rank=rank, score=item.score)
                     for rank, item in enumerate(matches, 1)}
            for source, matches in rankings.items()
        }
        top5 = [
            FusedMatch(
                faq_id=item.entry.faq_id, standard_question=item.entry.question, rrf_score=item.score,
                source_rankings=SourceRankings(**{
                    source: rows[item.entry.faq_id] for source, rows in positions.items()
                }),
            )
            for item in results.fused[:TOP_K]
        ]
        decision = "no_candidates"
        recommendation = None
        if top5:
            decision = "clarify"
            if not results.needs_confirmation:
                decision = "answer"
                recommendation = Recommendation(
                    faq_id=top5[0].faq_id, standard_question=top5[0].standard_question,
                    answer=results.fused[0].entry.answer, rrf_score=top5[0].rrf_score,
                )
            elif results.confirmation_options:
                decision = "choose"

        previews = []
        for item in results.confirmation_options:
            entry = item.entry
            excerpt = " ".join(entry.answer.split())
            suffix = "…" if len(excerpt) > ANSWER_PREVIEW_LENGTH else ""
            previews.append(ChoicePreview(
                faq_id=entry.faq_id, standard_question=entry.question,
                answer_preview=excerpt[:ANSWER_PREVIEW_LENGTH] + suffix,
            ))

        return SearchResponse(
            question=question,
            recommendation=recommendation,
            best_match=top5[0] if top5 else None,
            rankings=IndependentRankings(
                **{source: _top_matches(matches) for source, matches in rankings.items()},
            ),
            top5=top5,
            confidence=Confidence(
                decision=decision,
                needs_clarification=results.needs_confirmation,
                relative_margin=results.relative_margin,
                selectable_faq_ids=[item.faq_id for item in previews],
                choice_previews=previews,
            ),
        )


def _top_matches(ranking: Sequence[LexicalMatch | FAQMatch]) -> list[ModelMatch]:
    return [
        ModelMatch(faq_id=item.entry.faq_id, standard_question=item.entry.question, score=item.score)
        for item in ranking[:TOP_K]
    ]
