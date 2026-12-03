"""Recall relevant FAQ candidates and score their answers with both trained models."""

from dataclasses import dataclass
from pathlib import Path

import torch

from faq import FAQ_FILENAME, FAQEntry, FAQMatch, load_faq, rank_answers
from models import SiameseModel, load_models
from preprocessing import EncodingConfig, TextEncoder
from retrieval import (
    ACTIVE_POLICY_NAME, FUSION_POLICIES, CharacterTFIDF, FusionPolicy, LexicalMatch,
    fuse_ranks, has_clear_lexical_lead, lexical_gap, normalize_text,
)

PROJECT_DIR = Path(__file__).resolve().parent
ANSWER_BATCH_SIZE = 64
RECALL_LIMIT = 20
MIN_LEXICAL_SCORE = 0.06
MIN_LEXICAL_MARGIN = 0.012
MIN_LEXICAL_RATIO = 1.15
CLOSE_FUSION_MARGIN = 0.06
MIN_OPTION_SCORE = 0.045
MIN_OPTION_RATIO = 0.80



@dataclass(frozen=True)
class ModelMatches:
    model: str
    matches: tuple[FAQMatch, ...]


@dataclass(frozen=True)
class SearchRankings:
    lexical: tuple[LexicalMatch, ...]
    bilstm: ModelMatches
    bigru: ModelMatches
    @property
    def candidates(self) -> tuple[LexicalMatch, ...]:
        return self.lexical[:RECALL_LIMIT]


@dataclass(frozen=True)
class RetrievalResult(SearchRankings):
    fused: tuple[FAQMatch, ...]
    needs_confirmation: bool
    relative_margin: float | None
    confirmation_options: tuple[FAQMatch, ...]


class FAQMatcher:
    def __init__(
        self, entries: tuple[FAQEntry, ...], encoder: TextEncoder,
        models: dict[str, SiameseModel],
    ):
        self.entries = entries
        self._encoder = encoder
        self._models = models
        self._tfidf = CharacterTFIDF(entries)

        # Cache the original answer encodings, then select only the recalled rows for scoring.
        answer_ids = torch.tensor(
            [self._encoder.encode(entry.answer) for entry in entries], dtype=torch.long,
        )
        with torch.inference_mode():
            self._answer_vectors = {
                name: torch.cat([
                    model.encode(batch) for batch in answer_ids.split(ANSWER_BATCH_SIZE)
                ])
                for name, model in self._models.items()
            }

    @property
    def encoding_config(self) -> EncodingConfig:
        return self._encoder.config

    @property
    def loaded_models(self) -> tuple[tuple[str, SiameseModel], ...]:
        return tuple(self._models.items())

    def with_models(self, models: dict[str, SiameseModel]) -> "FAQMatcher":
        return FAQMatcher(self.entries, self._encoder, models)

    @classmethod
    def load(cls, project_dir: Path = PROJECT_DIR) -> "FAQMatcher":
        entries = load_faq(project_dir / "data" / FAQ_FILENAME)
        encoder = TextEncoder.load(project_dir / "config.json", project_dir / "vocab.json")
        config = encoder.config
        models = load_models(project_dir / "models", config.vocab_size, config.embedding_dim)
        return cls(entries, encoder, models)

    @torch.inference_mode()
    def _rank_models(
        self, query: str, indices: list[int]
    ) -> tuple[ModelMatches, ModelMatches]:
        if not indices:
            return ModelMatches("Siamese BiLSTM", ()), ModelMatches("Siamese BiGRU", ())

        # Break equal model scores in the original FAQ order, independently of lexical rank.
        indices = sorted(indices)
        candidates = tuple(self.entries[index] for index in indices)
        query_ids = torch.tensor([self._encoder.encode(query)], dtype=torch.long)
        results = []
        for name, model in self._models.items():
            answers = self._answer_vectors[name][indices]
            question = model.encode(query_ids).expand(len(candidates), -1)
            scores = model.score_encoded(question, answers).sigmoid().tolist()
            results.append(ModelMatches(name, rank_answers(candidates, scores, len(candidates))))
        bilstm, bigru = results
        return bilstm, bigru

    def search_full_bank(self, query: str) -> tuple[ModelMatches, ModelMatches]:
        """Original retrieval using all answers, for reproducible comparisons."""
        if not query.strip():
            raise ValueError("请输入一个问题。")
        return self._rank_models(query.strip(), list(range(len(self.entries))))

    def rankings(self, query: str) -> SearchRankings:
        query = query.strip()
        if not query:
            raise ValueError("请输入一个问题。")
        lexical = self._tfidf.rank(query)
        candidates = lexical[:RECALL_LIMIT]
        bilstm, bigru = self._rank_models(query, [candidate.index for candidate in candidates])
        return SearchRankings(lexical, bilstm, bigru)

    def search(
        self, query: str, *, policy: FusionPolicy | None = None, offer_choices: bool = True,
    ) -> RetrievalResult:
        return resolve_search(
            query, self.rankings(query), policy or FUSION_POLICIES[ACTIVE_POLICY_NAME],
            offer_choices=offer_choices,
        )


def resolve_search(
    query: str, rankings: SearchRankings, policy: FusionPolicy, *, offer_choices: bool = True,
) -> RetrievalResult:
    lexical, bilstm, bigru = rankings.lexical, rankings.bilstm, rankings.bigru
    fused = fuse_ranks(rankings.candidates, bilstm.matches, bigru.matches, query=query, policy=policy)
    relative_margin = (fused[0].score - fused[1].score) / fused[0].score if len(fused) > 1 else None
    options = _close_options(query, rankings, fused, relative_margin) if offer_choices else ()
    show_answer = not options and _can_show_answer(query, lexical, fused, bilstm, bigru)
    return RetrievalResult(lexical, bilstm, bigru, fused, not show_answer, relative_margin, options)


def _close_options(
    query: str, rankings: SearchRankings, fused: tuple[FAQMatch, ...], margin: float | None,
) -> tuple[FAQMatch, ...]:
    if (margin is None or margin > CLOSE_FUSION_MARGIN
            or normalize_text(query) == normalize_text(fused[0].entry.question)):
        return ()
    if rankings.lexical[0].score < MIN_LEXICAL_SCORE:
        return ()

    # Close model ranks are only meaningful when both options also have lexical support.
    raw_scores = {match.entry: match.score for match in rankings.candidates}
    threshold = max(MIN_OPTION_SCORE, MIN_OPTION_RATIO * max(raw_scores[m.entry] for m in fused[:2]))
    if any(raw_scores[match.entry] < threshold for match in fused[:2]):
        return ()

    return tuple(
        match for match in fused[:3]
        if raw_scores[match.entry] >= threshold
        and match.score >= fused[0].score * (1 - CLOSE_FUSION_MARGIN)
    )


def _can_show_answer(
    query: str, lexical: tuple[LexicalMatch, ...], fused: tuple[FAQMatch, ...],
    bilstm: ModelMatches, bigru: ModelMatches,
) -> bool:
    if not fused:
        return False
    winner = fused[0].entry
    if normalize_text(query) == normalize_text(winner.question):
        return True

    # A large recurrent score alone is weak evidence for an actionable FAQ answer.
    top = lexical[0]
    runner_score = lexical[1].score if len(lexical) > 1 else 0.0
    has_model_agreement = all(
        any(match.entry == winner for match in ranking.matches[:5])
        for ranking in (bilstm, bigru)
    )
    return (
        winner == top.entry
        and top.score >= MIN_LEXICAL_SCORE
        and lexical_gap(lexical) >= MIN_LEXICAL_MARGIN
        and top.score >= MIN_LEXICAL_RATIO * runner_score
        and (has_model_agreement or has_clear_lexical_lead(lexical))
    )
