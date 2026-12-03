"""HTTP client used by Gradio to reach the independent FAQ backend."""

import json
from http.client import HTTPException
from pathlib import Path
from tempfile import mkdtemp
from typing import TypeVar
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request

from pydantic import TypeAdapter, ValidationError

from backend.management_schemas import (
    CatalogFAQ, HistoryDetail, HistoryItem, ModelEvaluation, ModelInfo, Page,
    RetrievalEvaluation, SystemOverview, TrainingCheckpoint,
)
from backend.schemas import FAQDetail, HealthResponse, SearchRequest, SearchResponse
from dataset_import import MAX_IMPORT_BYTES
from local_runtime import LOOPBACK_HOST, local_http_opener, local_http_origin

DEFAULT_API_URL = f"http://{LOOPBACK_HOST}:8000"
ResponseModel = TypeVar("ResponseModel")


class FAQApiError(Exception):
    """A backend failure that can be shown in the existing result area."""


class FAQApiClient:
    def __init__(self, base_url: str = DEFAULT_API_URL):
        self.base_url = local_http_origin(base_url.strip() or DEFAULT_API_URL, numeric_localhost=True)
        self._opener = local_http_opener()

    def health(self) -> HealthResponse:
        return self._request("/health", HealthResponse, timeout=2.0)

    def search(self, question: str) -> SearchResponse:
        try:
            body = SearchRequest(question=question).model_dump_json().encode("utf-8")
        except ValidationError as error:
            raise FAQApiError("请输入一个问题。") from error
        return self._request("/api/faq/search", SearchResponse, body)

    def get_faq(self, faq_id: str) -> FAQDetail:
        return self._request(f"/api/faq/{quote(faq_id, safe='')}", FAQDetail)

    def overview(self) -> SystemOverview:
        return self._request("/api/system/overview", SystemOverview)

    def list_faq(self, page: int, page_size: int, q: str, category: str) -> Page[CatalogFAQ]:
        query = urlencode({"page": page, "page_size": page_size, "q": q, "category": category})
        return self._request(f"/api/faq?{query}", Page[CatalogFAQ])

    def list_models(self) -> list[ModelInfo]:
        return self._request("/api/models", list[ModelInfo])

    def get_model(self, model_id: str) -> ModelInfo:
        return self._request(f"/api/models/{quote(model_id, safe='')}", ModelInfo)

    def model_versions(self) -> dict:
        return self._request("/api/models/versions", dict)

    def register_version(self, run_id: str, name: str) -> dict:
        return self._request("/api/models/versions", dict, self._json({"run_id": run_id, "name": name}), timeout=30)

    def activate_version(self, version_id: str) -> dict:
        return self._request(f"/api/models/versions/{quote(version_id, safe='')}/activate", dict, b"{}", timeout=60)

    def export_version(self, version_id: str) -> str:
        try:
            with self._opener.open(f"{self.base_url}/api/models/versions/{quote(version_id, safe='')}/export",
                                   timeout=30) as response:
                name = Path(response.headers.get_filename() or "weights.pth").name
                contents = response.read()
            destination = Path(mkdtemp(prefix="faq-export-")) / name
            destination.write_bytes(contents)
            return str(destination)
        except HTTPError as error:
            error.close()
            raise FAQApiError(f"权重导出失败（HTTP {error.code}）。") from error
        except (OSError, HTTPException) as error:
            raise FAQApiError("无法读取或保存本机权重。") from error

    def list_evaluations(self) -> list[ModelEvaluation]:
        return self._request("/api/evaluations", list[ModelEvaluation])

    def list_training_checkpoints(self) -> list[TrainingCheckpoint]:
        return self._request("/api/training/checkpoints", list[TrainingCheckpoint])

    def dataset_statistics(self) -> dict:
        return self._request("/api/dataset/statistics", dict)

    def import_dataset(self, source: str, path: Path, mapping: dict, *, save: bool) -> dict:
        with path.open("rb") as handle:
            contents = handle.read(MAX_IMPORT_BYTES + 1)
        if len(contents) > MAX_IMPORT_BYTES:
            raise FAQApiError("文件超过 128 MiB。")
        suffix = "" if save else "/preview"
        return self._request(f"/api/dataset/imports/{source}{suffix}", dict, contents, timeout=180, headers={
            "Content-Type": "application/octet-stream",
            "X-FAQ-Column-Mapping": json.dumps(mapping, ensure_ascii=True),
        })

    def dataset_operation(self, resource: str, payload: dict, *, save: bool) -> dict:
        suffix = "" if save else "/preview"
        return self._request(f"/api/dataset/{resource}{suffix}", dict, self._json(payload), timeout=30)

    def training_devices(self) -> list[str]:
        return self._request("/api/training/capabilities", dict)["devices"]

    def training_runs(self) -> list[dict]:
        return self._request("/api/training/runs", list[dict])

    def training_run(self, identifier: str) -> dict:
        return self._request(f"/api/training/runs/{quote(identifier, safe='')}", dict)

    def start_training(self, payload: dict) -> dict:
        return self._request("/api/training/runs", dict, self._json(payload))

    def start_training_batch(self, configs: list[dict]) -> list[dict]:
        return self._request("/api/training/batches", list[dict], self._json(configs))

    def training_action(self, identifier: str, action: str) -> dict:
        return self._request(f"/api/training/runs/{quote(identifier, safe='')}/{action}", dict, b"{}")

    @staticmethod
    def _json(payload: dict | list) -> bytes:
        return json.dumps(payload, ensure_ascii=False, allow_nan=False).encode()

    def get_evaluation(self, model_id: str) -> ModelEvaluation:
        return self._request(f"/api/evaluations/{quote(model_id, safe='')}", ModelEvaluation)

    def retrieval_evaluation(self) -> RetrievalEvaluation:
        return self._request("/api/evaluations/retrieval", RetrievalEvaluation)

    def list_history(self, page: int, page_size: int, q: str, decision: str) -> Page[HistoryItem]:
        params = {"page": page, "page_size": page_size, "q": q}
        if decision:
            params["decision"] = decision
        return self._request(f"/api/history?{urlencode(params)}", Page[HistoryItem])

    def get_history(self, history_id: int) -> HistoryDetail:
        return self._request(f"/api/history/{history_id}", HistoryDetail)

    def _request(
        self, path: str, response_model: type[ResponseModel], body: bytes | None = None,
        *, timeout: float = 10.0, headers: dict | None = None,
    ) -> ResponseModel:
        try:
            request = Request(
                self.base_url + path, data=body,
                headers=headers if headers is not None else (
                    {"Content-Type": "application/json; charset=utf-8"} if body is not None else {}
                ),
            )
            with self._opener.open(request, timeout=timeout) as response:
                return TypeAdapter(response_model).validate_json(response.read())
        except HTTPError as error:
            detail = None
            with error:
                if path.startswith(("/api/dataset/", "/api/training/", "/api/models/versions")) and error.code in (404, 409, 413, 422):
                    try:
                        detail = json.load(error).get("detail")
                    except (OSError, ValueError):
                        pass
            if isinstance(detail, str):
                raise FAQApiError(detail) from error
            if error.code == 503:
                message = "FAQ 后端尚未就绪，请检查后端服务日志。"
            elif error.code == 422 and body is not None:
                message = "FAQ 后端未接受查询内容（HTTP 422），请检查问题后重试。"
            elif error.code == 500:
                message = "FAQ 后端处理失败（HTTP 500），请稍后重试或查看本地后端日志。"
            elif error.code == 404 and body is None:
                message = "未找到该条记录，请刷新列表后重试。"
            else:
                message = f"FAQ 后端请求失败（HTTP {error.code}）。"
            raise FAQApiError(message) from error
        except (OSError, HTTPException) as error:
            if isinstance(error, TimeoutError):
                raise FAQApiError("本地 FAQ 后端请求超时，请稍后重试。") from error
            reason = "（连接超时）" if isinstance(error, URLError) and isinstance(error.reason, TimeoutError) else ""
            raise FAQApiError(f"无法连接 FAQ 后端{reason}，请确认 {self.base_url} 正在运行。") from error
        except ValidationError as error:
            raise FAQApiError("FAQ 后端返回的数据格式不匹配，请确认前后端版本一致。") from error
        except ValueError as error:
            raise FAQApiError(f"FAQ 后端地址无法使用：{self.base_url}") from error
