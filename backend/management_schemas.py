"""Response models shared by the local management endpoints."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, FiniteFloat

from .schemas import FAQDetail, HealthResponse, SearchDecision, SearchResponse


class Page[T](BaseModel):
    items: list[T]
    total: int
    page: int
    page_size: int


class LocalFile(BaseModel):
    path: str
    status: Literal["present", "missing", "invalid"]
    size_bytes: int | None = None
    modified_at: datetime | None = None


class CatalogFAQ(FAQDetail):
    category: str | None


class CategoryCount(BaseModel):
    category: str | None
    count: int


class CatalogInfo(BaseModel):
    count: int | None
    categories: list[CategoryCount]
    source: LocalFile


class EncodingInfo(BaseModel):
    vocab_size: int
    max_len: int
    pad_id: int
    unk_id: int
    embedding_dim: int


class ArchitectureInfo(BaseModel):
    class_name: str
    hidden_dim: int
    recurrent_layers: int
    bidirectional: bool
    dropout: float


class ModelInfo(BaseModel):
    model_id: str
    name: str
    status: Literal["loaded", "unavailable"]
    checkpoint: LocalFile
    loaded_at: datetime | None = None
    device: str | None = None
    dtype: str | None = None
    eval_mode: bool | None = None
    parameter_count: int | None = None
    encoding: EncodingInfo | None = None
    architecture: ArchitectureInfo | None = None


class ConfusionMatrix(BaseModel):
    # The notebook's binary label order is 0 (unmatched), then 1 (matched).
    labels: tuple[str, str] = ("不匹配", "匹配")
    rows: Literal["actual"] = "actual"
    columns: Literal["predicted"] = "predicted"
    values: tuple[tuple[int, int], tuple[int, int]]


class ClassificationMetrics(BaseModel):
    accuracy: FiniteFloat
    precision: FiniteFloat
    recall: FiniteFloat
    f1: FiniteFloat
    test_loss: FiniteFloat | None = None
    confusion_matrix: ConfusionMatrix
    sample_count: int


class EpochMetric(BaseModel):
    epoch: int
    value: FiniteFloat


class ModelEvaluation(BaseModel):
    model_id: str
    name: str
    test_source: LocalFile
    history_source: LocalFile
    classification: ClassificationMetrics | None
    recorded_epochs: int | None
    best_validation_accuracy: EpochMetric | None
    best_validation_loss: EpochMetric | None
    history: dict[str, list[FiniteFloat | None]] | None


class TrainingCheckpoint(BaseModel):
    model_id: str
    name: str
    filename: str
    checkpoint: LocalFile
    load_status: Literal["loaded", "unavailable"]
    device: str | None
    best_epoch: int | None
    best_validation_accuracy: EpochMetric | None
    best_validation_loss: EpochMetric | None
    test_metrics: ClassificationMetrics | None
    history_source: LocalFile
    test_source: LocalFile


class RetrievalMetrics(BaseModel):
    hits_at_1: int
    hits_at_5: int
    recall_at_1: FiniteFloat
    recall_at_5: FiniteFloat
    mrr: FiniteFloat


class RetrievalBenchmark(BaseModel):
    policy: str
    scope: str
    queries: int
    recalled_at_20: int
    methods: dict[str, RetrievalMetrics]


class RetrievalEvaluation(BaseModel):
    source: LocalFile
    benchmark: RetrievalBenchmark | None


class HistoryItem(BaseModel):
    id: int
    asked_at: datetime
    question: str
    decision: SearchDecision
    recommended_faq_id: str | None
    top_faq_id: str | None
    latency_ms: FiniteFloat


class HistoryDetail(HistoryItem):
    result: SearchResponse


class HistoryStatus(BaseModel):
    status: Literal["ready", "unavailable"]
    total: int | None
    last_asked_at: datetime | None = None


class RetrievalConfig(BaseModel):
    recall_method: Literal["TF-IDF"] = "TF-IDF"
    fusion_method: Literal["RRF"] = "RRF"
    candidate_limit: int
    result_limit: int
    policy: str


class SystemOverview(BaseModel):
    started_at: datetime
    inference: HealthResponse
    faq: CatalogInfo
    encoding_source: LocalFile
    vocabulary_source: LocalFile
    models: list[ModelInfo]
    retrieval: RetrievalConfig
    evaluation_models_available: int
    retrieval_benchmark_available: bool
    history: HistoryStatus
