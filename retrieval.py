"""Character TF-IDF over FAQ questions and answer passages, and rank fusion."""

import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from math import log, sqrt

from faq import FAQEntry, FAQMatch
from intent import intent_agreement, question_intents

QUESTION_WEIGHT = 0.4
ANSWER_WEIGHT = 0.6
UNIGRAM_WEIGHT = 0.45
RRF_K = 10
RRF_WEIGHTS = (5, 1, 1)
CLEAR_LEAD_WEIGHTS = (12, 1, 1)
CLEAR_LEAD_SCORE = 0.10
CLEAR_LEAD_MARGIN = 0.035
ANSWER_SENTENCE_BREAK = re.compile(r"[。！？；!?;\n]+")


def normalize_text(text: str) -> str:
    return "".join(char for char in unicodedata.normalize("NFKC", text).casefold()
                   if char.isalnum())


def _counts(text: str) -> Counter[str]:
    text = normalize_text(text)
    return Counter(
        text[start:start + size]
        for size in (1, 2, 3, 4)
        for start in range(len(text) - size + 1)
    )


def _similarity(query: dict[str, float], document: dict[str, float]) -> float:
    return sum(weight * document.get(term, 0.0) for term, weight in query.items())


@dataclass(frozen=True)
class LexicalMatch:
    entry: FAQEntry
    index: int
    score: float
    question_score: float
    answer_score: float


class CharacterTFIDF:
    def __init__(self, entries: Sequence[FAQEntry]):
        self._entries = entries
        questions = [_counts(entry.question) for entry in entries]
        answers = []
        for entry in entries:
            parts = [
                part for part in ANSWER_SENTENCE_BREAK.split(entry.answer)
                if len(normalize_text(part)) >= 6
            ]
            answers.append([_counts(part) for part in parts or [entry.answer]])
        document_frequency: Counter[str] = Counter()
        for question, passages in zip(questions, answers, strict=True):
            terms = set(question)
            for passage in passages:
                terms.update(passage)
            document_frequency.update(terms)
        self._idf = {
            term: 1 + log((1 + len(entries)) / (1 + frequency))
            for term, frequency in document_frequency.items()
        }
        self._unknown_idf = 1 + log(1 + len(entries))
        self._questions = [self._vector(question) for question in questions]
        self._answers = [[self._vector(passage) for passage in passages] for passages in answers]

    def _vector(self, counts: Counter[str]) -> dict[str, float]:
        weights = {
            term: (1 + log(count)) * self._idf.get(term, self._unknown_idf)
            * (UNIGRAM_WEIGHT if len(term) == 1 else 1)
            for term, count in counts.items()
        }
        norm = sqrt(sum(weight ** 2 for weight in weights.values()))
        if not norm:
            return {}
        # Unknown grams still contribute to the query norm so out-of-domain terms reduce similarity.
        return {term: weight / norm for term, weight in weights.items() if term in self._idf}

    def rank(self, query: str) -> tuple[LexicalMatch, ...]:
        vector = self._vector(_counts(query))
        matches = []
        for index, (entry, question, passages) in enumerate(
            zip(self._entries, self._questions, self._answers, strict=True)
        ):
            question_score = _similarity(vector, question)
            answer_score = max(_similarity(vector, passage) for passage in passages)
            score = QUESTION_WEIGHT * question_score + ANSWER_WEIGHT * answer_score
            if score > 0:
                matches.append(LexicalMatch(entry, index, score, question_score, answer_score))
        return tuple(sorted(matches, key=lambda match: match.score, reverse=True))


def lexical_gap(ranking: Sequence[LexicalMatch]) -> float:
    if not ranking:
        return 0.0
    return ranking[0].score - (ranking[1].score if len(ranking) > 1 else 0.0)


def has_clear_lexical_lead(ranking: Sequence[LexicalMatch]) -> bool:
    return bool(ranking and ranking[0].score >= CLEAR_LEAD_SCORE
                and lexical_gap(ranking) >= CLEAR_LEAD_MARGIN)


def rrf_weights(lexical: Sequence[LexicalMatch]) -> tuple[int, int, int]:
    # Trust a clearly separated lexical leader more than a near tie.
    return CLEAR_LEAD_WEIGHTS if has_clear_lexical_lead(lexical) else RRF_WEIGHTS


@dataclass(frozen=True)
class FusionPolicy:
    weights: tuple[int, int, int]
    clear_lead_weights: tuple[int, int, int]
    intent_strength: float = 0.0

    def weights_for(self, ranking: Sequence[LexicalMatch]) -> tuple[int, int, int]:
        return self.clear_lead_weights if has_clear_lexical_lead(ranking) else self.weights


BASELINE_POLICY = FusionPolicy(RRF_WEIGHTS, CLEAR_LEAD_WEIGHTS)

# Clear-lead weights are the same as the regular weights for fixed-weight policies.
FUSION_POLICIES = {
    "previous": BASELINE_POLICY,
    "equal": FusionPolicy((1, 1, 1), (1, 1, 1)),
    "lexical_3": FusionPolicy((3, 1, 1), (3, 1, 1)),
    "lexical_5": FusionPolicy((5, 1, 1), (5, 1, 1)),
    "lexical_8": FusionPolicy((8, 1, 1), (8, 1, 1)),
    "bilstm_emphasis": FusionPolicy((5, 2, 1), (12, 2, 1)),
    "bigru_emphasis": FusionPolicy((5, 1, 2), (12, 1, 2)),
    "intent_light": FusionPolicy((5, 1, 1), (12, 1, 1), 0.15),
    "intent_moderate": FusionPolicy((5, 1, 1), (12, 1, 1), 0.30),
    "intent_lexical_8": FusionPolicy((8, 1, 1), (12, 1, 1), 0.30),
    "intent_lexical_12": FusionPolicy((12, 1, 1), (16, 1, 1), 0.30),
}
ACTIVE_POLICY_NAME = "intent_lexical_8"


def rank_with_intent(
    query: str, lexical: Sequence[LexicalMatch], strength: float,
) -> Sequence[LexicalMatch]:
    query_tags = question_intents(query)
    if not query_tags or not strength:
        return lexical

    def score(match: LexicalMatch) -> float:
        agreement = intent_agreement(query_tags, question_intents(match.entry.question))
        return match.score * (1 + strength * agreement)

    return sorted(lexical, key=score, reverse=True)


def fuse_ranks(
    lexical: Sequence[LexicalMatch], bilstm: Sequence[FAQMatch], bigru: Sequence[FAQMatch],
    *, query: str = "", policy: FusionPolicy = BASELINE_POLICY,
) -> tuple[FAQMatch, ...]:
    # Keep score scales independent. Intent changes only the lexical order supplied to RRF.
    lexical_order = rank_with_intent(query, lexical, policy.intent_strength)
    scores: dict[FAQEntry, float] = {}
    for weight, ranking in zip(policy.weights_for(lexical), (lexical_order, bilstm, bigru), strict=True):
        for rank, match in enumerate(ranking, 1):
            scores[match.entry] = scores.get(match.entry, 0.0) + weight / (RRF_K + rank)
    return tuple(
        FAQMatch(entry, score)
        for entry, score in sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
    )
